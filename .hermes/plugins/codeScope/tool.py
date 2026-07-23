import base64
import importlib.util
import io
import csv
import gzip
import json
import multiprocessing
import os
import re
import shlex
import sqlite3
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from vaoforce_common.docker_runtime import (
    container_exec_async,
    container_pid_status,
    container_terminate_pid,
    get_docker_client,
)
from vaoforce_common import vaoforce_workspace

CONTAINER_HELPER_DIR = "/app/VAOForce/workdir/kernel_lab_tools"


SUPPORTED_TEMPLATES = {
    "rms_norm": {
        "terms": ["rms_norm", "RMSNorm"],
        "default_shape": {"x": [2048, 4096]},
    },
    "rotary_embedding": {
        "terms": ["rotary_embedding", "apply_rotary_emb", "rotary_emb"],
        "default_shape": {
            "q": [2048, 32, 128],
            "k": [2048, 8, 128],
            "positions": [2048],
        },
    },
    "silu_and_mul": {
        "terms": ["silu_and_mul", "SiLUAndMul", "fused_silu"],
        "default_shape": {"x": [2048, 4096], "gate": [2048, 4096]},
    },
}


OP_CAPTURE_HELPER = r"""
import functools
import importlib
import json
import os
import sys
import time


_COUNTS = {}
_INSTALLED = []


def _write_meta():
    path = os.environ.get("VAOFORCE_CAPTURE_META")
    if not path:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    existing = {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            existing = json.load(handle)
    except Exception:
        existing = {}
    installed = list(dict.fromkeys((existing.get("installed_wrappers") or []) + _INSTALLED))
    call_counts = dict(existing.get("call_counts") or {})
    for key, value in _COUNTS.items():
        call_counts[key] = max(int(call_counts.get(key) or 0), int(value or 0))
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({
            "installed_wrappers": installed,
            "call_counts": call_counts,
        }, handle, ensure_ascii=False, indent=2)


def _tensor_summary(value):
    if not hasattr(value, "shape") or not hasattr(value, "dtype"):
        return None
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "stride": list(value.stride()) if hasattr(value, "stride") else None,
        "device": str(value.device) if hasattr(value, "device") else None,
        "requires_grad": bool(getattr(value, "requires_grad", False)),
    }


def _value_summary(value):
    tensor = _tensor_summary(value)
    if tensor is not None:
        return {"kind": "tensor", **tensor}
    if isinstance(value, (int, float, str, bool)) or value is None:
        return {"kind": "scalar", "value": value}
    if isinstance(value, (list, tuple)):
        return {"kind": type(value).__name__, "items": [_value_summary(v) for v in value[:8]]}
    return {"kind": type(value).__name__, "repr": repr(value)[:240]}


def _write_sample(name, args, kwargs):
    output = os.environ.get("VAOFORCE_CAPTURE_OUTPUT")
    if not output:
        return
    max_calls = int(os.environ.get("VAOFORCE_CAPTURE_MAX_CALLS", "8"))
    count = _COUNTS.get(name, 0)
    if count >= max_calls:
        return
    _COUNTS[name] = count + 1
    _write_meta()
    sample = {
        "op": name,
        "call_index": count,
        "pid": os.getpid(),
        "time": time.time(),
        "args": [_value_summary(v) for v in args],
        "kwargs": {k: _value_summary(v) for k, v in kwargs.items()},
    }
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(sample, ensure_ascii=False) + "\n")
    _write_meta()


def _wrap(module, name):
    fn = getattr(module, name, None)
    if not callable(fn) or getattr(fn, "__vaoforce_wrapped__", False):
        return False

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        _write_sample(name, args, kwargs)
        return fn(*args, **kwargs)

    wrapped.__vaoforce_wrapped__ = True
    setattr(module, name, wrapped)
    _INSTALLED.append(name)
    _write_meta()
    return True


def _resolve_module_like(module_name):
    if module_name.startswith("torch.ops."):
        import torch
        try:
            import vllm._custom_ops  # noqa: F401
        except Exception:
            pass
        try:
            import vllm.model_executor.layers.attention.attention  # noqa: F401
        except Exception:
            pass
        obj = torch.ops
        for part in module_name.split(".")[2:]:
            obj = getattr(obj, part)
        return obj
    return importlib.import_module(module_name)


def _wrap_dotted(module_name, target_path):
    try:
        obj = _resolve_module_like(module_name)
    except Exception as exc:
        print(f"VAOFORCE_CAPTURE failed to import {module_name}: {exc}", file=sys.stderr, flush=True)
        return False
    parts = [part for part in target_path.split(".") if part]
    if not parts:
        return False
    parent = obj
    for part in parts[:-1]:
        parent = getattr(parent, part, None)
        if parent is None:
            return False
    return _wrap(parent, parts[-1])


def install():
    target = os.environ.get("VAOFORCE_CAPTURE_OP", "").strip()
    if not target:
        return
    target_module = os.environ.get("VAOFORCE_CAPTURE_TARGET_MODULE", "").strip()
    target_function = os.environ.get("VAOFORCE_CAPTURE_TARGET_FUNCTION", "").strip()
    if target_module and target_function:
        installed = [_wrap_dotted(target_module, target_function)]
        _write_meta()
        print(f"VAOFORCE_CAPTURE installed dotted wrapper: {target_module}.{target_function} -> {installed}", flush=True)
        return
    names_by_target = {
        "rms_norm": ["rms_norm", "fused_add_rms_norm"],
        "rotary_embedding": ["rotary_embedding", "batched_rotary_embedding"],
        "apply_rotary_emb": ["rotary_embedding", "batched_rotary_embedding"],
        "silu_and_mul": ["silu_and_mul"],
    }
    names = names_by_target.get(target, [target])
    try:
        import vllm._custom_ops as custom_ops
    except Exception as exc:
        print(f"VAOFORCE_CAPTURE failed to import vllm._custom_ops: {exc}", file=sys.stderr, flush=True)
        return
    installed = [name for name in names if _wrap(custom_ops, name)]
    _write_meta()
    print(f"VAOFORCE_CAPTURE installed wrappers: {installed}", flush=True)


install()
"""


SITE_CUSTOMIZE = """import vaoforce_op_capture\n"""


REPLAY_FIXTURE_CAPTURE_HELPER = r"""
import functools
import importlib
import json
import os
import sys
import time

import torch


_COUNTS = {}


def _clone_value(value, cpu: bool):
    if isinstance(value, torch.Tensor):
        tensor = value.detach().clone()
        if cpu:
            tensor = tensor.cpu()
        return tensor
    if isinstance(value, tuple):
        return tuple(_clone_value(item, cpu) for item in value)
    if isinstance(value, list):
        return [_clone_value(item, cpu) for item in value]
    if isinstance(value, dict):
        return {key: _clone_value(item, cpu) for key, item in value.items()}
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return {"__unsupported_type__": type(value).__name__, "repr": repr(value)[:512]}


def _summary(value):
    if isinstance(value, torch.Tensor):
        return {
            "kind": "tensor",
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "stride": list(value.stride()),
            "device": str(value.device),
        }
    if isinstance(value, tuple):
        return {"kind": "tuple", "items": [_summary(item) for item in value]}
    if isinstance(value, list):
        return {"kind": "list", "items": [_summary(item) for item in value]}
    if isinstance(value, dict):
        return {"kind": "dict", "items": {key: _summary(item) for key, item in value.items()}}
    return {"kind": type(value).__name__, "repr": repr(value)[:240]}


def _write_fixture(name, call_index, args, kwargs, expected):
    fixture_path = os.environ.get("VAOFORCE_FIXTURE_OUTPUT")
    summary_path = os.environ.get("VAOFORCE_FIXTURE_SUMMARY")
    if not fixture_path:
        return
    cpu = os.environ.get("VAOFORCE_FIXTURE_CPU", "1") != "0"
    include_expected = os.environ.get("VAOFORCE_FIXTURE_INCLUDE_EXPECTED", "1") != "0"
    fixture = {
        "args": _clone_value(args, cpu),
        "kwargs": _clone_value(kwargs, cpu),
        "meta": {
            "op": name,
            "call_index": call_index,
            "pid": os.getpid(),
            "time": time.time(),
            "tensors_saved_on_cpu": cpu,
        },
    }
    if include_expected:
        fixture["expected"] = _clone_value(expected, cpu)
    os.makedirs(os.path.dirname(fixture_path), exist_ok=True)
    torch.save(fixture, fixture_path)
    if summary_path:
        os.makedirs(os.path.dirname(summary_path), exist_ok=True)
        summary = {
            "op": name,
            "call_index": call_index,
            "fixture_path": fixture_path,
            "args": _summary(args),
            "kwargs": _summary(kwargs),
            "expected": _summary(expected) if include_expected else None,
        }
        with open(summary_path, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)


def _wrap(module, name):
    fn = getattr(module, name, None)
    if not callable(fn) or getattr(fn, "__vaoforce_fixture_wrapped__", False):
        return False

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        result = fn(*args, **kwargs)
        max_calls = int(os.environ.get("VAOFORCE_FIXTURE_MAX_CALLS", "1"))
        count = _COUNTS.get(name, 0)
        if count < max_calls:
            _COUNTS[name] = count + 1
            _write_fixture(name, count, args, kwargs, result)
        return result

    wrapped.__vaoforce_fixture_wrapped__ = True
    setattr(module, name, wrapped)
    return True


def _resolve_module_like(module_name):
    if module_name.startswith("torch.ops."):
        import torch
        try:
            import vllm._custom_ops  # noqa: F401
        except Exception:
            pass
        try:
            import vllm.model_executor.layers.attention.attention  # noqa: F401
        except Exception:
            pass
        obj = torch.ops
        for part in module_name.split(".")[2:]:
            obj = getattr(obj, part)
        return obj
    return importlib.import_module(module_name)


def _wrap_dotted(module_name, target_path):
    try:
        obj = _resolve_module_like(module_name)
    except Exception as exc:
        print(f"VAOFORCE_FIXTURE failed to import {module_name}: {exc}", file=sys.stderr, flush=True)
        return False
    parts = [part for part in target_path.split(".") if part]
    if not parts:
        return False
    parent = obj
    for part in parts[:-1]:
        parent = getattr(parent, part, None)
        if parent is None:
            return False
    return _wrap(parent, parts[-1])


def install():
    target = os.environ.get("VAOFORCE_FIXTURE_OP", "").strip()
    if not target:
        return
    target_module = os.environ.get("VAOFORCE_FIXTURE_TARGET_MODULE", "").strip()
    target_function = os.environ.get("VAOFORCE_FIXTURE_TARGET_FUNCTION", "").strip()
    if target_module and target_function:
        installed = [_wrap_dotted(target_module, target_function)]
        print(f"VAOFORCE_FIXTURE installed dotted wrapper: {target_module}.{target_function} -> {installed}", flush=True)
        return
    names_by_target = {
        "rms_norm": ["rms_norm", "fused_add_rms_norm"],
        "rotary_embedding": ["rotary_embedding", "batched_rotary_embedding"],
        "apply_rotary_emb": ["rotary_embedding", "batched_rotary_embedding"],
        "silu_and_mul": ["silu_and_mul"],
    }
    names = names_by_target.get(target, [target])
    try:
        import vllm._custom_ops as custom_ops
    except Exception as exc:
        print(f"VAOFORCE_FIXTURE failed to import vllm._custom_ops: {exc}", file=sys.stderr, flush=True)
        return
    installed = [name for name in names if _wrap(custom_ops, name)]
    print(f"VAOFORCE_FIXTURE installed wrappers: {installed}", flush=True)


install()
"""


def vaoforce_home() -> Path:
    return vaoforce_workspace()


def workflow_root() -> Path:
    path = vaoforce_home() / "logs" / "kernelLab_workflows"
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_status(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(f"{path.suffix}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def read_status(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def slugify(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")
    return cleaned[:80] or "kernel"


def app_root() -> Path:
    return Path(__file__).resolve().parents[3]


def load_torch_trace_summary_module():
    script_path = (
        app_root() / "scripts" / "evidence_summary" / "summarize_torch_trace.py"
    )
    if not script_path.exists():
        raise FileNotFoundError(f"Trace summary script not found: {script_path}")
    spec = importlib.util.spec_from_file_location(
        "vaoforce_summarize_torch_trace", script_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load trace summary script: {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compact_trace_summary_for_response(summary: dict, top: int) -> dict:
    return {
        "source": summary.get("source"),
        "kind": summary.get("kind"),
        "trace_name": summary.get("trace_name"),
        "record_shapes": summary.get("record_shapes"),
        "profile_memory": summary.get("profile_memory"),
        "event_counts": summary.get("event_counts"),
        "focus_regex": summary.get("focus_regex"),
        "top_operators": (summary.get("top_operators") or [])[:top],
        "top_kernels": (summary.get("top_kernels") or [])[:top],
        "focused_operators": (summary.get("focused_operators") or [])[:top],
        "focused_kernels": (summary.get("focused_kernels") or [])[:top],
        "kernel_to_operator_candidates": (
            summary.get("kernel_to_operator_candidates") or []
        )[:top],
        "next_questions": summary.get("next_questions") or [],
    }


def summarize_torch_trace(params, **kwargs):
    del kwargs
    trace_path = params.get("trace_path")
    if not trace_path:
        return json.dumps(
            {"success": False, "error": "Missing required parameter: trace_path"}
        )
    path = Path(trace_path)
    if not path.exists():
        return json.dumps(
            {"success": False, "error": f"Trace path does not exist: {path}"}
        )
    focus_regex = params.get("focus_regex") or "moe|fused_moe|attention|rms|gemm|triton"
    top = int(params.get("top") or 20)
    mapping_limit = int(params.get("mapping_limit") or top)
    try:
        module = load_torch_trace_summary_module()
        summary = module.summarize_trace(path, focus_regex, top, mapping_limit)
        output_path = params.get("output_path")
        output = (
            Path(output_path)
            if output_path
            else vaoforce_workspace()
            / "evidence_summaries"
            / f"{slugify(path.name)}_{int(time.time())}.summary.json"
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return json.dumps(
            {
                "success": True,
                "summary_path": str(output),
                "summary": compact_trace_summary_for_response(summary, min(top, 10)),
            },
            ensure_ascii=False,
        )
    except Exception as exc:
        return json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False)


def infer_template(kernel_name: str, explicit: str | None = None) -> str | None:
    if explicit:
        return explicit
    lowered = kernel_name.lower()
    for template, data in SUPPORTED_TEMPLATES.items():
        if any(term.lower() in lowered for term in data["terms"]):
            return template
    return None


def search_vllm_wrappers(
    vllm_repo: Path, template: str, kernel_name: str
) -> list[dict]:
    terms = sorted(
        set(SUPPORTED_TEMPLATES.get(template, {}).get("terms", []) + [kernel_name])
    )
    roots = [
        vllm_repo / "vllm" / "_custom_ops.py",
        vllm_repo / "vllm" / "model_executor" / "layers",
        vllm_repo / "vllm" / "model_executor" / "models",
    ]
    files = []
    for root in roots:
        if root.is_file():
            files.append(root)
        elif root.is_dir():
            files.extend(root.rglob("*.py"))

    matches = []
    for path in files:
        try:
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        for index, line in enumerate(lines, start=1):
            if any(term in line for term in terms):
                start = max(1, index - 3)
                end = min(len(lines), index + 3)
                matches.append(
                    {
                        "path": str(path),
                        "line": index,
                        "match": line.strip(),
                        "context": "\n".join(lines[start - 1 : end]),
                    }
                )
                if len(matches) >= 30:
                    return matches
    return matches


SEARCH_VLLM_WRAPPERS_HELPER = r"""
import argparse
import ast
import importlib
import importlib.metadata
import json
import sys
from pathlib import Path


def validate_vllm_package(package_dir: Path) -> None:
    required = [
        package_dir / "__init__.py",
        package_dir / "_custom_ops.py",
        package_dir / "model_executor" / "layers",
        package_dir / "model_executor" / "models",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Resolved vLLM package is missing expected files/directories: "
            + ", ".join(missing)
        )


def imported_vllm_info() -> dict:
    module = importlib.import_module("vllm")
    package_dir = Path(module.__file__).resolve().parent
    validate_vllm_package(package_dir)
    try:
        dist = importlib.metadata.distribution("vllm")
        distribution = {
            "name": dist.metadata.get("Name"),
            "version": dist.version,
            "location": str(Path(dist.locate_file("")).resolve()),
        }
    except Exception:
        distribution = None
    # Validate important modules import from the same package tree. This avoids
    # mixing a source checkout with another installed vLLM.
    custom_ops = importlib.import_module("vllm._custom_ops")
    layers = importlib.import_module("vllm.model_executor.layers")
    imported_paths = {
        "vllm": str(Path(module.__file__).resolve()),
        "vllm._custom_ops": str(Path(custom_ops.__file__).resolve()),
        "vllm.model_executor.layers": str(Path(layers.__file__).resolve()),
    }
    for name, path in imported_paths.items():
        if not Path(path).is_relative_to(package_dir):
            raise RuntimeError(f"{name} imports from {path}, not active package {package_dir}")
    return {
        "repo_path": str(package_dir.parent),
        "package_path": str(package_dir),
        "module_file": str(Path(module.__file__).resolve()),
        "distribution": distribution,
        "imported_paths": imported_paths,
        "resolved_by": "import_vllm",
    }


def resolve_active_vllm(explicit: str | None) -> dict:
    if explicit:
        root = Path(explicit).resolve()
        package_dir = root / "vllm" if (root / "vllm").is_dir() else root
        validate_vllm_package(package_dir)
        return {
            "repo_path": str(package_dir.parent),
            "package_path": str(package_dir),
            "module_file": str(package_dir / "__init__.py"),
            "distribution": None,
            "imported_paths": {},
            "resolved_by": "explicit_path",
        }
    return imported_vllm_info()


def call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = call_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    if isinstance(node, ast.Call):
        return call_name(node.func)
    return ""


def source_context(lines: list[str], lineno: int, radius: int = 3) -> str:
    start = max(1, lineno - radius)
    end = min(len(lines), lineno + radius)
    return "\n".join(lines[start - 1:end])


def node_end_lineno(node: ast.AST) -> int:
    return int(getattr(node, "end_lineno", getattr(node, "lineno", 1)))


def iter_calls(node: ast.AST) -> list[dict]:
    calls = []
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            name = call_name(child.func)
            if name:
                calls.append({
                    "name": name,
                    "line": getattr(child, "lineno", 0),
                    "source": ast.get_source_segment(getattr(node, "_source", ""), child) or "",
                })
    calls.sort(key=lambda item: item["line"])
    return calls


def summarize_call(name: str) -> str:
    lowered = name.lower()
    if lowered.endswith(".size") or lowered == "size" or ".size" in lowered:
        return "Reads tensor dimensions to derive M/N/K sizes, expert counts, token counts, or output shapes before dispatch."
    if lowered.endswith(".stride") or ".stride" in lowered:
        return "Checks tensor memory layout. Fused kernels often require specific strides for coalesced loads and correct pointer arithmetic."
    if "is_contiguous" in lowered:
        return "Validates contiguous memory layout. Non-contiguous inputs may require copies or cannot use this fast path."
    if lowered.endswith(".view") or ".view" in lowered:
        return "Creates a metadata-only tensor reshape to match the kernel's expected logical layout."
    if "torch.empty_like" in lowered:
        return "Allocates an output/intermediate tensor matching an existing tensor's shape, dtype, and device."
    if "torch.empty" in lowered:
        return "Allocates output or workspace buffers that the fused kernel will write into."
    if lowered == "max" or lowered.endswith(".max") or ".max" in lowered:
        return "Computes a bound used for workspace sizing, padding, or selecting a safe kernel configuration."
    if "valueerror" in lowered:
        return "Guardrail for unsupported shapes/layouts/configurations before launching a low-level kernel."
    if "notimplementederror" in lowered:
        return "Unsupported feature path. This indicates the wrapper intentionally rejects a mode instead of silently falling back."
    if "get_config" in lowered or "_get_config" in lowered:
        return "Selects dtype/quantization/kernel tuning configuration for the MoE path."
    if "functools.partial" in lowered:
        return "Binds selected configuration parameters into a callable, usually preparing a specialized kernel invocation."
    if "moeactivation.from_str" in lowered:
        return "Parses the configured MoE activation function, which affects expert intermediate size and fused activation behavior."
    if "adjust_n_for_activation" in lowered:
        return "Adjusts the expert intermediate dimension for activation packing/gating requirements before allocating buffers."
    if "moe_kernel_quantize_input" in lowered:
        return "Quantizes or prepares hidden states for a quantized MoE kernel path. This can be a meaningful pre-kernel cost."
    if "_prepare_expert_assignment" in lowered or "prepare_expert_assignment" in lowered:
        return "Builds token-to-expert routing metadata from top-k ids/weights so the grouped MoE kernel can process experts efficiently."
    if "topk" in lowered:
        return "Reads or prepares router top-k expert selections and weights for MoE dispatch."
    if "fusedmoe" in lowered or "moe" in lowered:
        return "Mixture-of-Experts helper or kernel wrapper, usually preparing routing, quantization, or expert GEMM dispatch."
    if "rms_norm" in lowered:
        return "RMS normalization over the hidden dimension, usually scaling activations by rsqrt(mean(x^2)+eps) and a learned weight."
    if "rotary" in lowered or "rope" in lowered:
        return "Applies rotary positional embedding to query/key tensors before attention."
    if "silu" in lowered:
        return "Applies the SiLU activation and multiplies by the paired gate/up projection tensor."
    if "qkv" in lowered or "q_proj" in lowered or "k_proj" in lowered or "v_proj" in lowered:
        return "Linear projection that produces query/key/value or related hidden representations."
    if "attn" in lowered or "attention" in lowered:
        return "Attention kernel/wrapper operating on projected query/key/value tensors and KV cache metadata."
    if "mlp" in lowered:
        return "Feed-forward/MLP block, often including gate/up/down projections and activation fusion."
    if "norm" in lowered:
        return "Normalization or normalization-adjacent operation."
    if "torch.ops" in lowered:
        return "PyTorch custom operator dispatch, likely backed by vLLM native extension or registered op."
    return "Call made by the wrapper; inspect source/context for exact behavior."


def call_analysis_category(name: str) -> str:
    lowered = name.lower()
    if any(term in lowered for term in ["size", "stride", "is_contiguous", "valueerror", "notimplementederror"]):
        return "Shape, Layout, And Validity Checks"
    if any(term in lowered for term in ["get_config", "_get_config", "moeactivation", "functools.partial"]):
        return "Kernel Configuration Selection"
    if any(term in lowered for term in ["torch.empty", "empty_like", ".view", "max"]):
        return "Buffer Allocation And Tensor Layout"
    if any(term in lowered for term in ["prepare_expert_assignment", "topk"]):
        return "Expert Routing Preparation"
    if any(term in lowered for term in ["quantize", "adjust_n_for_activation", "fusedmoe", "moe"]):
        return "MoE Kernel Input Preparation"
    return "Other Wrapper Work"


def grouped_call_analysis(calls: list[dict]) -> list[tuple[str, list[dict]]]:
    groups: dict[str, list[dict]] = {}
    for call in calls:
        groups.setdefault(call_analysis_category(call.get("name", "")), []).append(call)
    order = [
        "Shape, Layout, And Validity Checks",
        "Kernel Configuration Selection",
        "Buffer Allocation And Tensor Layout",
        "Expert Routing Preparation",
        "MoE Kernel Input Preparation",
        "Other Wrapper Work",
    ]
    return [(name, groups[name]) for name in order if groups.get(name)]


def group_meaning(category: str) -> str:
    meanings = {
        "Shape, Layout, And Validity Checks": (
            "The wrapper first proves that tensor shapes, strides, and supported modes match the fused kernel contract. "
            "These checks decide whether the fast path is legal and prevent launching kernels with invalid pointer/layout assumptions."
        ),
        "Kernel Configuration Selection": (
            "These calls choose dtype, quantization mode, activation type, and tuned kernel parameters. "
            "They affect which MoE implementation runs and how much workspace/output storage is needed."
        ),
        "Buffer Allocation And Tensor Layout": (
            "These calls allocate outputs/workspaces and reshape tensors into the layout expected by the kernel. "
            "They are not the main compute kernel, but excessive allocation or layout conversion can affect latency."
        ),
        "Expert Routing Preparation": (
            "These calls transform router top-k outputs into token-to-expert metadata. "
            "For MoE, this routing setup determines grouping, sorting, and the work each expert kernel receives."
        ),
        "MoE Kernel Input Preparation": (
            "These calls prepare hidden states or expert dimensions for the actual fused MoE compute path, "
            "including quantization and activation-related dimension adjustment."
        ),
        "Other Wrapper Work": (
            "Additional Python wrapper work around the target call. Inspect if it appears on the hot path or repeats per token."
        ),
    }
    return meanings.get(category, "")


class WrapperVisitor(ast.NodeVisitor):
    def __init__(self, path: Path, source: str, terms: list[str], limit: int):
        self.path = path
        self.source = source
        self.lines = source.splitlines()
        self.terms = [term.lower() for term in terms]
        self.limit = limit
        self.matches = []
        self.scope = []
        self.function_stack = []

    def term_hit(self, text: str) -> bool:
        lowered = text.lower()
        return any(term in lowered for term in self.terms)

    def add_match(self, kind: str, node: ast.AST, name: str) -> None:
        lineno = getattr(node, "lineno", 1)
        enclosing = self.function_stack[-1] if self.function_stack else None
        pre_calls = []
        enclosing_calls = []
        if enclosing is not None:
            enclosing_calls = iter_calls(enclosing)
            pre_calls = [
                {**call, "purpose": summarize_call(call["name"])}
                for call in enclosing_calls
                if call["line"] and call["line"] < lineno
            ][-12:]
        self.matches.append({
            "path": str(self.path),
            "line": lineno,
            "end_line": node_end_lineno(node),
            "kind": kind,
            "qualified_name": ".".join(self.scope + ([name] if name else [])),
            "enclosing_function": ".".join(self.scope) if enclosing is not None else None,
            "match": name,
            "source": ast.get_source_segment(self.source, node) or "",
            "context": source_context(self.lines, lineno),
            "pre_kernel_work": pre_calls,
            "enclosing_calls": [
                {**call, "purpose": summarize_call(call["name"])}
                for call in enclosing_calls[:40]
            ],
            "purpose": summarize_call(name),
        })

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if self.term_hit(node.name):
            self.add_match("class_def", node, node.name)
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        node._source = self.source
        if self.term_hit(node.name):
            self.add_match("function_def", node, node.name)
        self.scope.append(node.name)
        self.function_stack.append(node)
        self.generic_visit(node)
        self.function_stack.pop()
        self.scope.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.visit_FunctionDef(node)

    def visit_Call(self, node: ast.Call) -> None:
        name = call_name(node.func)
        if name and self.term_hit(name):
            self.add_match("call", node, name)
        self.generic_visit(node)


def find_implementation_matches(repo: Path, terms: list[str], limit: int) -> list[dict]:
    search_roots = [
        repo / "csrc",
        repo / "vllm" / "csrc",
        repo / "vllm" / "model_executor" / "layers",
        repo / "vllm" / "_custom_ops.py",
        repo / "vllm" / "_aiter_ops.py",
    ]
    suffixes = {".py", ".cpp", ".cc", ".cxx", ".cu", ".cuh", ".hip", ".h", ".hpp"}
    files = []
    for root in search_roots:
        if root.is_file():
            files.append(root)
        elif root.is_dir():
            files.extend(path for path in root.rglob("*") if path.suffix in suffixes)

    out = []
    lowered_terms = [term.lower() for term in terms]
    for path in files:
        try:
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        for lineno, line in enumerate(lines, start=1):
            lowered = line.lower()
            if not any(term in lowered for term in lowered_terms):
                continue
            out.append({
                "path": str(path),
                "line": lineno,
                "match": line.strip(),
                "context": source_context(lines, lineno, radius=5),
                "purpose": summarize_call(line),
            })
            if len(out) >= limit:
                return out
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vllm-repo", default=None)
    parser.add_argument("--terms-json", required=True)
    parser.add_argument("--limit", type=int, default=30)
    args = parser.parse_args()

    vllm_info = resolve_active_vllm(args.vllm_repo)
    repo = Path(vllm_info["repo_path"])
    terms = json.loads(args.terms_json)

    roots = [
        repo / "vllm" / "_custom_ops.py",
        repo / "vllm" / "model_executor" / "layers",
        repo / "vllm" / "model_executor" / "models",
    ]
    files = []
    for root in roots:
        if root.is_file():
            files.append(root)
        elif root.is_dir():
            files.extend(root.rglob("*.py"))

    matches = []
    for path in files:
        try:
            source = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        try:
            tree = ast.parse(source, filename=str(path))
        except SyntaxError:
            continue
        visitor = WrapperVisitor(path, source, terms, args.limit - len(matches))
        visitor.visit(tree)
        matches.extend(visitor.matches)
        if len(matches) >= args.limit:
            matches = matches[: args.limit]
            break

    implementation_matches = find_implementation_matches(repo, terms, args.limit)

    print(json.dumps({
        "repo_path": str(repo),
        "package_path": vllm_info["package_path"],
        "distribution": vllm_info["distribution"],
        "imported_paths": vllm_info["imported_paths"],
        "resolved_by": vllm_info["resolved_by"],
        "matches": matches,
        "implementation_matches": implementation_matches,
        "search_method": "python_import_plus_ast",
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
"""


BUILD_VLLM_OPERATOR_INDEX_HELPER = r"""
import argparse
import ast
import importlib
import importlib.metadata
import json
import re
from pathlib import Path


KERNEL_NAME_RE = re.compile(r"(kernel|triton|aiter|moe|rms|rotary|rope|silu|paged|attention|gemm)", re.I)
SOURCE_SUFFIXES = {".py", ".cpp", ".cc", ".cxx", ".cu", ".cuh", ".hip", ".h", ".hpp"}
INDEX_SCHEMA_VERSION = "location_only_v2"


def validate_vllm_package(package_dir: Path) -> None:
    required = [
        package_dir / "__init__.py",
        package_dir / "_custom_ops.py",
        package_dir / "model_executor" / "layers",
        package_dir / "model_executor" / "models",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Resolved vLLM package is incomplete: " + ", ".join(missing))


def resolve_active_vllm(explicit: str | None) -> dict:
    if explicit:
        root = Path(explicit).resolve()
        package_dir = root / "vllm" if (root / "vllm").is_dir() else root
    else:
        module = importlib.import_module("vllm")
        package_dir = Path(module.__file__).resolve().parent
    validate_vllm_package(package_dir)
    try:
        dist = importlib.metadata.distribution("vllm")
        distribution = {
            "name": dist.metadata.get("Name"),
            "version": dist.version,
            "location": str(Path(dist.locate_file("")).resolve()),
        }
    except Exception:
        distribution = None
    return {
        "repo_path": str(package_dir.parent),
        "package_path": str(package_dir),
        "module_file": str(package_dir / "__init__.py"),
        "distribution": distribution,
        "resolved_by": "explicit_path" if explicit else "import_vllm",
    }


def call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = call_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    if isinstance(node, ast.Call):
        return call_name(node.func)
    return ""


def source_context(lines: list[str], lineno: int, radius: int = 3) -> str:
    start = max(1, lineno - radius)
    end = min(len(lines), lineno + radius)
    return "\n".join(lines[start - 1:end])


def collect_source_files(package_dir: Path, max_files: int | None = None) -> list[Path]:
    roots = [
        package_dir / "_custom_ops.py",
        package_dir / "_aiter_ops.py",
        package_dir / "model_executor" / "layers",
        package_dir / "model_executor" / "models",
        package_dir.parent / "csrc",
        package_dir / "csrc",
    ]
    files = []
    seen = set()
    for root in roots:
        if root.is_file() and root not in seen:
            files.append(root); seen.add(root)
        elif root.is_dir():
            for path in root.rglob("*"):
                if path.is_file() and path.suffix in SOURCE_SUFFIXES and path not in seen:
                    files.append(path); seen.add(path)
                    if max_files and len(files) >= max_files:
                        return files
    return files


class PyIndexVisitor(ast.NodeVisitor):
    def __init__(self, path: Path, source: str, include_context: bool):
        self.path = path
        self.source = source
        self.lines = source.splitlines()
        self.include_context = include_context
        self.scope = []
        self.functions = []
        self.classes = []
        self.calls = []

    def maybe_context(self, lineno: int) -> dict:
        return {}

    def qname(self, name: str) -> str:
        return ".".join(self.scope + [name])

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.classes.append({
            "name": node.name,
            "qualified_name": self.qname(node.name),
            "path": str(self.path),
            "line": node.lineno,
            "end_line": int(getattr(node, "end_lineno", node.lineno)),
            "bases": [call_name(base) for base in node.bases],
            **self.maybe_context(node.lineno),
        })
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.functions.append({
            "name": node.name,
            "qualified_name": self.qname(node.name),
            "path": str(self.path),
            "line": node.lineno,
            "end_line": int(getattr(node, "end_lineno", node.lineno)),
            "args": [arg.arg for arg in node.args.args],
            "decorators": [call_name(dec) for dec in node.decorator_list],
            **self.maybe_context(node.lineno),
        })
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.visit_FunctionDef(node)

    def visit_Call(self, node: ast.Call) -> None:
        name = call_name(node.func)
        if name:
            item = {
                "name": name,
                "path": str(self.path),
                "line": getattr(node, "lineno", 0),
                "end_line": int(getattr(node, "end_lineno", getattr(node, "lineno", 0))),
                "scope": ".".join(self.scope),
            }
            self.calls.append(item)
        self.generic_visit(node)


def parse_python_file(path: Path, include_context: bool) -> dict:
    source = path.read_text(encoding="utf-8", errors="ignore")
    tree = ast.parse(source, filename=str(path))
    visitor = PyIndexVisitor(path, source, include_context)
    visitor.visit(tree)
    return {
        "functions": visitor.functions,
        "classes": visitor.classes,
        "calls": visitor.calls,
    }


def text_matches(path: Path, include_context: bool) -> list[dict]:
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return []
    out = []
    for lineno, line in enumerate(lines, start=1):
        if KERNEL_NAME_RE.search(line):
            item = {
                "path": str(path),
                "line": lineno,
                "end_line": lineno,
                "_match_text": line.strip(),
            }
            out.append(item)
    return out[:200]


def build_index(package_dir: Path, include_context: bool, max_files: int | None) -> dict:
    files = collect_source_files(package_dir, max_files=max_files)
    functions = []
    classes = []
    calls = []
    native_matches = []
    for path in files:
        if path.suffix == ".py":
            try:
                parsed = parse_python_file(path, include_context)
                functions.extend(parsed["functions"])
                classes.extend(parsed["classes"])
                calls.extend(parsed["calls"])
            except SyntaxError:
                native_matches.extend(text_matches(path, include_context))
        else:
            native_matches.extend(text_matches(path, include_context))

    calls_by_scope = {}
    upstream_calls_by_tail = {}
    for call in calls:
        calls_by_scope.setdefault(call["scope"], []).append(call)
        if not call["path"].endswith("_custom_ops.py"):
            upstream_calls_by_tail.setdefault(call["name"].split(".")[-1], []).append(call)

    custom_ops = []
    for fn in functions:
        if fn["path"].endswith("_custom_ops.py"):
            downstream = []
            for scope, scope_calls in calls_by_scope.items():
                if scope.startswith(fn["qualified_name"]):
                    downstream.extend(
                        call for call in scope_calls if call["path"] == fn["path"]
                    )
            custom_ops.append({
                "name": fn["name"],
                "qualified_name": fn["qualified_name"],
                "definition": fn,
                "downstream_calls": downstream,
                "upstream_call_sites": [],
                "implementation_hints": [],
            })

    for op in custom_ops:
        name = op["name"]
        op["upstream_call_sites"].extend(upstream_calls_by_tail.get(name, []))
        for match in native_matches:
            match_text = match.get("_match_text", "")
            if name.lower() in match_text.lower() or name.lower() in Path(match["path"]).name.lower():
                op["implementation_hints"].append({k: v for k, v in match.items() if not k.startswith("_")})

    kernels = []
    for fn in functions:
        if KERNEL_NAME_RE.search(fn["name"]) or any("triton.jit" in d for d in fn.get("decorators", [])):
            fn_calls = calls_by_scope.get(fn["qualified_name"], [])
            related_ops = [
                op["name"] for op in custom_ops
                if op["name"].lower() in fn["qualified_name"].lower()
                or any(op["name"].lower() in call["name"].lower() for call in fn_calls)
            ]
            kernels.append({
                "name": fn["name"],
                "qualified_name": fn["qualified_name"],
                "kind": "python_or_triton",
                "definition": fn,
                "calls": fn_calls,
                "called_by_ops": related_ops,
            })
    for match in native_matches:
        public_match = {k: v for k, v in match.items() if not k.startswith("_")}
        kernels.append({
            "name": Path(match["path"]).name,
            "kind": "native_source_hint",
            "definition": public_match,
            "calls": [],
            "called_by_ops": [
                op["name"] for op in custom_ops if op["name"].lower() in match.get("_match_text", "").lower()
            ],
        })

    return {
        "schema_version": INDEX_SCHEMA_VERSION,
        "files_scanned": [str(path) for path in files],
        "operators": custom_ops,
        "kernels": kernels,
        "stats": {
            "num_files": len(files),
            "num_operators": len(custom_ops),
            "num_kernels": len(kernels),
            "num_calls": len(calls),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vllm-repo", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--include-source-context", action="store_true")
    parser.add_argument("--max-files", type=int, default=None)
    args = parser.parse_args()

    vllm_info = resolve_active_vllm(args.vllm_repo)
    package_dir = Path(vllm_info["package_path"])
    index = build_index(package_dir, args.include_source_context, args.max_files)
    index["vllm_package"] = vllm_info
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": args.output, "stats": index["stats"], "vllm_package": vllm_info}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
"""


def operator_index_markdown(index: dict, container_name: str) -> str:
    package = index.get("vllm_package") or {}
    dist = package.get("distribution") or {}
    stats = index.get("stats") or {}
    operators = index.get("operators") or []
    kernels = index.get("kernels") or []

    lines = [
        f"# vLLM Operator Index: `{container_name}`",
        "",
        "## Summary",
        "",
        f"- vLLM repo: `{package.get('repo_path')}`",
        f"- vLLM package: `{package.get('package_path')}`",
        f"- Version: `{dist.get('version') or 'unknown'}`",
        f"- Files scanned: `{stats.get('num_files', 0)}`",
        f"- Operators indexed: `{stats.get('num_operators', 0)}`",
        f"- Kernels / implementation hints indexed: `{stats.get('num_kernels', 0)}`",
        f"- Call sites indexed: `{stats.get('num_calls', 0)}`",
        "",
        "## How To Use This Index",
        "",
        "- Use `operators` to answer: where is a vLLM custom op wrapper defined, who calls it, and what does it call?",
        "- Use `kernels` to answer: where is a likely native/Triton implementation and which operator references it?",
        "- Use this Markdown file for browsing and the JSON file for precise programmatic lookup.",
        "",
        "## Operators",
        "",
    ]

    for op in operators[:60]:
        definition = op.get("definition") or {}
        lines.extend(
            [
                f"### `{op.get('name')}`",
                "",
                f"- Definition: `{definition.get('path')}:{definition.get('line')}`",
                f"- Qualified name: `{op.get('qualified_name')}`",
                f"- Downstream calls: `{len(op.get('downstream_calls') or [])}`",
                f"- Upstream call sites: `{len(op.get('upstream_call_sites') or [])}`",
                f"- Implementation hints: `{len(op.get('implementation_hints') or [])}`",
            ]
        )
        upstream = op.get("upstream_call_sites") or []
        if upstream:
            lines.append("- Called from:")
            for call in upstream[:5]:
                lines.append(
                    f"  - `{call.get('scope')}` at `{call.get('path')}:{call.get('line')}`"
                )
        downstream = op.get("downstream_calls") or []
        if downstream:
            lines.append("- Calls:")
            for call in downstream[:8]:
                lines.append(f"  - `{call.get('name')}` at line `{call.get('line')}`")
        hints = op.get("implementation_hints") or []
        if hints:
            lines.append("- Likely implementation locations:")
            for hint in hints[:5]:
                lines.append(
                    f"  - `{hint.get('path')}:{hint.get('line')}-{hint.get('end_line', hint.get('line'))}`"
                )
        lines.append("")

    lines.extend(["## Kernels / Implementation Hints", ""])
    for kernel in kernels[:80]:
        definition = kernel.get("definition") or {}
        lines.extend(
            [
                f"### `{kernel.get('name')}`",
                "",
                f"- Kind: `{kernel.get('kind')}`",
                f"- Location: `{definition.get('path')}:{definition.get('line')}`",
                f"- Called by ops: `{', '.join(kernel.get('called_by_ops') or []) or 'unknown'}`",
            ]
        )
        calls = kernel.get("calls") or []
        if calls:
            lines.append("- Internal calls:")
            for call in calls[:8]:
                lines.append(f"  - `{call.get('name')}` at line `{call.get('line')}`")
        lines.append("")

    if len(operators) > 60 or len(kernels) > 80:
        lines.extend(
            [
                "## Truncation Notice",
                "",
                "This Markdown summary is intentionally truncated for readability. Use the JSON index for complete data.",
                "",
            ]
        )
    return "\n".join(lines)


def write_operator_index_sqlite(index: dict, sqlite_path: Path) -> None:
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = sqlite_path.with_suffix(sqlite_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    conn = sqlite3.connect(tmp_path)
    try:
        conn.execute("PRAGMA journal_mode=OFF")
        conn.execute("PRAGMA synchronous=OFF")
        conn.executescript("""
            CREATE TABLE metadata (
                key TEXT PRIMARY KEY,
                value TEXT
            );
            CREATE TABLE operators (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                qualified_name TEXT,
                path TEXT,
                line INTEGER,
                end_line INTEGER,
                args_json TEXT,
                decorators_json TEXT,
                upstream_count INTEGER,
                downstream_count INTEGER,
                implementation_hint_count INTEGER
            );
            CREATE TABLE operator_upstream_calls (
                operator_name TEXT,
                call_name TEXT,
                path TEXT,
                line INTEGER,
                end_line INTEGER,
                scope TEXT
            );
            CREATE TABLE operator_downstream_calls (
                operator_name TEXT,
                call_name TEXT,
                path TEXT,
                line INTEGER,
                end_line INTEGER,
                scope TEXT
            );
            CREATE TABLE implementation_hints (
                operator_name TEXT,
                path TEXT,
                line INTEGER,
                end_line INTEGER
            );
            CREATE TABLE kernels (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                qualified_name TEXT,
                kind TEXT,
                path TEXT,
                line INTEGER,
                end_line INTEGER,
                called_by_ops_json TEXT,
                calls_count INTEGER
            );
            CREATE TABLE kernel_calls (
                kernel_name TEXT,
                call_name TEXT,
                path TEXT,
                line INTEGER,
                end_line INTEGER,
                scope TEXT
            );
            CREATE INDEX idx_operators_name ON operators(name);
            CREATE INDEX idx_operators_path ON operators(path);
            CREATE INDEX idx_kernels_name ON kernels(name);
            CREATE INDEX idx_kernels_path ON kernels(path);
            CREATE INDEX idx_upstream_operator ON operator_upstream_calls(operator_name);
            CREATE INDEX idx_downstream_operator ON operator_downstream_calls(operator_name);
            CREATE INDEX idx_hints_operator ON implementation_hints(operator_name);
            """)

        metadata = {
            "schema_version": index.get("schema_version"),
            "vllm_package": index.get("vllm_package"),
            "stats": index.get("stats"),
        }
        conn.executemany(
            "INSERT INTO metadata(key, value) VALUES (?, ?)",
            [
                (key, json.dumps(value, ensure_ascii=False))
                for key, value in metadata.items()
            ],
        )

        for op in index.get("operators") or []:
            definition = op.get("definition") or {}
            upstream = op.get("upstream_call_sites") or []
            downstream = op.get("downstream_calls") or []
            hints = op.get("implementation_hints") or []
            conn.execute(
                """
                INSERT INTO operators(
                    name, qualified_name, path, line, end_line, args_json, decorators_json,
                    upstream_count, downstream_count, implementation_hint_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    op.get("name"),
                    op.get("qualified_name"),
                    definition.get("path"),
                    definition.get("line"),
                    definition.get("end_line"),
                    json.dumps(definition.get("args") or [], ensure_ascii=False),
                    json.dumps(definition.get("decorators") or [], ensure_ascii=False),
                    len(upstream),
                    len(downstream),
                    len(hints),
                ),
            )
            conn.executemany(
                """
                INSERT INTO operator_upstream_calls(operator_name, call_name, path, line, end_line, scope)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        op.get("name"),
                        call.get("name"),
                        call.get("path"),
                        call.get("line"),
                        call.get("end_line"),
                        call.get("scope"),
                    )
                    for call in upstream
                ],
            )
            conn.executemany(
                """
                INSERT INTO operator_downstream_calls(operator_name, call_name, path, line, end_line, scope)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        op.get("name"),
                        call.get("name"),
                        call.get("path"),
                        call.get("line"),
                        call.get("end_line"),
                        call.get("scope"),
                    )
                    for call in downstream
                ],
            )
            conn.executemany(
                """
                INSERT INTO implementation_hints(operator_name, path, line, end_line)
                VALUES (?, ?, ?, ?)
                """,
                [
                    (
                        op.get("name"),
                        hint.get("path"),
                        hint.get("line"),
                        hint.get("end_line"),
                    )
                    for hint in hints
                ],
            )

        for kernel in index.get("kernels") or []:
            definition = kernel.get("definition") or {}
            calls = kernel.get("calls") or []
            conn.execute(
                """
                INSERT INTO kernels(name, qualified_name, kind, path, line, end_line, called_by_ops_json, calls_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    kernel.get("name"),
                    kernel.get("qualified_name"),
                    kernel.get("kind"),
                    definition.get("path"),
                    definition.get("line"),
                    definition.get("end_line"),
                    json.dumps(kernel.get("called_by_ops") or [], ensure_ascii=False),
                    len(calls),
                ),
            )
            conn.executemany(
                """
                INSERT INTO kernel_calls(kernel_name, call_name, path, line, end_line, scope)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        kernel.get("name"),
                        call.get("name"),
                        call.get("path"),
                        call.get("line"),
                        call.get("end_line"),
                        call.get("scope"),
                    )
                    for call in calls
                ],
            )

        conn.commit()
    finally:
        conn.close()
    tmp_path.replace(sqlite_path)


def build_vllm_operator_index(params, **kwargs):
    del kwargs
    container_name = params.get("container_name")
    if not container_name:
        return json.dumps(
            {"success": False, "error": "Missing required parameter: container_name"}
        )
    container_workdir = params.get("container_workdir") or CONTAINER_HELPER_DIR
    output_path = params.get("output_path") or str(
        Path(container_workdir) / "vllm_operator_index.json"
    )
    host_output_root = Path(
        params.get("host_output_root") or (vaoforce_home() / "kernel_lab_indexes")
    )
    host_output_root.mkdir(parents=True, exist_ok=True)
    host_index_path = (
        host_output_root / f"{slugify(container_name)}_vllm_operator_index.json"
    )
    host_markdown_path = (
        host_output_root / f"{slugify(container_name)}_vllm_operator_index.md"
    )
    host_sqlite_path = (
        host_output_root / f"{slugify(container_name)}_vllm_operator_index.sqlite"
    )
    if (
        host_index_path.exists()
        and host_markdown_path.exists()
        and not params.get("force_rebuild")
    ):
        index = json.loads(host_index_path.read_text(encoding="utf-8"))
        if index.get("schema_version") == "location_only_v2":
            if not host_sqlite_path.exists():
                write_operator_index_sqlite(index, host_sqlite_path)
            return json.dumps(
                {
                    "success": True,
                    "cached": True,
                    "container_name": container_name,
                    "container_index_path": output_path,
                    "host_index_path": str(host_index_path),
                    "host_markdown_path": str(host_markdown_path),
                    "host_sqlite_path": str(host_sqlite_path),
                    "stats": index.get("stats"),
                    "vllm_package": index.get("vllm_package"),
                },
                ensure_ascii=False,
            )

    docker_client = get_docker_client()
    container = docker_client.containers.get(container_name)
    helper_path = str(Path(container_workdir) / "build_vllm_operator_index.py")
    put_container_file(container, helper_path, BUILD_VLLM_OPERATOR_INDEX_HELPER)
    command = (
        "python3 " + shlex.quote(helper_path) + " --output " + shlex.quote(output_path)
    )
    if params.get("vllm_repo_path"):
        command += " --vllm-repo " + shlex.quote(params["vllm_repo_path"])
    if params.get("include_source_context", False):
        command += " --include-source-context"
    if params.get("max_files"):
        command += " --max-files " + shlex.quote(str(params["max_files"]))
    result = container.exec_run(f"bash -lc {shlex.quote(command)}")
    output = getattr(result, "output", b"").decode("utf-8", errors="replace").strip()
    if getattr(result, "exit_code", 1) != 0:
        return json.dumps({"success": False, "error": output})
    payload = json.loads(output or "{}")
    index_raw = read_container_text(container_name, output_path)
    index = json.loads(index_raw)
    host_index_path.write_text(index_raw, encoding="utf-8")
    host_markdown_path.write_text(
        operator_index_markdown(index, container_name), encoding="utf-8"
    )
    write_operator_index_sqlite(index, host_sqlite_path)
    return json.dumps(
        {
            "success": True,
            "container_name": container_name,
            "container_index_path": output_path,
            "host_index_path": str(host_index_path),
            "host_markdown_path": str(host_markdown_path),
            "host_sqlite_path": str(host_sqlite_path),
            "stats": payload.get("stats"),
            "vllm_package": payload.get("vllm_package"),
        },
        ensure_ascii=False,
    )


def put_container_file(container, path: str, content: str) -> None:
    target = Path(path)
    data = content.encode("utf-8")
    encoded = base64.b64encode(data).decode("ascii")
    script = (
        "import base64, pathlib, sys; "
        "path=pathlib.Path(sys.argv[1]); "
        "path.parent.mkdir(parents=True, exist_ok=True); "
        "path.write_bytes(base64.b64decode(sys.stdin.read().encode('ascii')))"
    )
    command = (
        f"python3 -c {shlex.quote(script)} {shlex.quote(str(target))} "
        f"<<'VAOFORCE_B64'\n{encoded}\nVAOFORCE_B64"
    )
    result = container.exec_run(f"bash -lc {shlex.quote(command)}")
    output = getattr(result, "output", b"").decode("utf-8", errors="replace")
    if getattr(result, "exit_code", 1) != 0:
        raise RuntimeError(f"Failed to write helper file {path}: {output}")


def read_container_file(container_name: str, path: str) -> str:
    docker_client = get_docker_client()
    container = docker_client.containers.get(container_name)
    result = container.exec_run(f"bash -lc {shlex.quote('cat ' + shlex.quote(path))}")
    output = getattr(result, "output", b"").decode("utf-8", errors="replace")
    if getattr(result, "exit_code", 1) != 0:
        return ""
    return output


def build_cli_args(flags: dict | None) -> str:
    args = []
    for key, value in (flags or {}).items():
        if value is None:
            args.append(str(key))
        else:
            args.append(f"{key} {shlex.quote(str(value))}")
    return " ".join(args)


def wait_http_ready(port: int, timeout_s: int = 300) -> bool:
    deadline = time.time() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        try:
            with urlopen(url, timeout=2) as response:
                if 200 <= response.status < 500:
                    return True
        except Exception:
            time.sleep(1)
    return False


def send_vllm_probe_request(
    port: int, model: str, request_payload: dict | None = None
) -> tuple[bool, str]:
    payload = request_payload or {
        "model": model,
        "messages": [{"role": "user", "content": "Say hello in one short sentence."}],
        "max_tokens": 8,
        "temperature": 0,
    }
    if "messages" not in payload and "prompt" in payload:
        prompt = payload.pop("prompt")
        payload["messages"] = [{"role": "user", "content": str(prompt)}]
    payload.setdefault("model", model)
    body = json.dumps(payload).encode("utf-8")
    request = Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=120) as response:
            return True, response.read().decode("utf-8", errors="replace")[:2000]
    except URLError as exc:
        return False, str(exc)


def build_capture_fallback_candidates(
    params: dict, signature_meta: dict | None = None
) -> list[dict]:
    target_op = str(params.get("target_op") or "")
    target_module = params.get("target_module")
    target_function = params.get("target_function")
    candidates = []
    if target_module and target_function:
        candidates.append(
            {
                "target_module": target_module,
                "target_function": target_function,
                "reason": "original requested target",
            }
        )
    if "attention" in target_op or target_function == "unified_attention_with_output":
        candidates.extend(
            [
                {
                    "target_module": "torch.ops.vllm",
                    "target_function": "unified_attention_with_output",
                    "reason": "registered vLLM torch custom op path",
                },
                {
                    "target_module": "vllm.model_executor.layers.attention.attention",
                    "target_function": "unified_attention_with_output",
                    "reason": "module-level wrapper before torch custom op dispatch",
                },
                {
                    "target_module": "vllm.model_executor.layers.attention.attention",
                    "target_function": "Attention.forward",
                    "reason": "attention layer class method",
                },
                {
                    "target_module": "vllm.v1.attention.backends.rocm_aiter_unified_attn",
                    "target_function": "RocmAiterUnifiedAttentionImpl.forward",
                    "reason": "ROCm AITER unified attention backend",
                },
                {
                    "target_module": "vllm.v1.attention.backends.rocm_attn",
                    "target_function": "RocmAttentionImpl.forward",
                    "reason": "ROCm attention backend",
                },
            ]
        )
    seen = set()
    unique = []
    for candidate in candidates:
        key = (candidate.get("target_module"), candidate.get("target_function"))
        if key in seen:
            continue
        seen.add(key)
        unique.append(candidate)
    return unique


def run_signature_capture_workflow(status_file: str, params: dict) -> None:
    status_path = Path(status_file)
    container_name = params["container_name"]
    model = params["model"]
    target_op = params["target_op"]
    port = int(params.get("serve_port") or 18090)
    container_workdir = params.get("container_workdir") or CONTAINER_HELPER_DIR
    signature_path = params.get("signature_path") or str(
        Path(container_workdir).parent
        / "kernel_lab_signatures"
        / f"{slugify(target_op)}_{int(time.time())}.jsonl"
    )
    signature_meta_path = str(Path(signature_path).with_suffix(".meta.json"))
    serve_log_file = params.get("serve_log_file") or str(
        Path(container_workdir).parent
        / "kernel_lab_logs"
        / f"{slugify(target_op)}_serve.log"
    )
    serve_cfg = {
        "--host": "0.0.0.0",
        "--port": port,
        **(params.get("serve_cfg") or {}),
    }
    # Hard rule: signature capture relies on Python hooks. Non-eager graph/compile
    # paths can bypass hooks or break when torch.ops is monkey patched.
    serve_cfg["--enforce-eager"] = None
    if params.get("compilation_config"):
        serve_cfg["--compilation-config"] = json.dumps(params["compilation_config"])
    docker_client = get_docker_client()
    container = docker_client.containers.get(container_name)
    helper_dir = Path(container_workdir)
    try:
        put_container_file(
            container, str(helper_dir / "vaoforce_op_capture.py"), OP_CAPTURE_HELPER
        )
        put_container_file(
            container, str(helper_dir / "sitecustomize.py"), SITE_CUSTOMIZE
        )
        command = (
            f"export PYTHONPATH={shlex.quote(str(helper_dir))}:$PYTHONPATH; "
            f"export VAOFORCE_CAPTURE_OP={shlex.quote(target_op)}; "
            f"export VAOFORCE_CAPTURE_TARGET_MODULE={shlex.quote(str(params.get('target_module') or ''))}; "
            f"export VAOFORCE_CAPTURE_TARGET_FUNCTION={shlex.quote(str(params.get('target_function') or ''))}; "
            f"export VAOFORCE_CAPTURE_OUTPUT={shlex.quote(signature_path)}; "
            f"export VAOFORCE_CAPTURE_META={shlex.quote(signature_meta_path)}; "
            f"export VAOFORCE_CAPTURE_MAX_CALLS={int(params.get('max_calls') or 16)}; "
            f"vllm serve {shlex.quote(model)} {build_cli_args(serve_cfg)}"
        )
        status = read_status(status_path)
        status.update(
            {
                "stage": "starting_serve",
                "command": command,
                "signature_path": signature_path,
                "signature_meta_path": signature_meta_path,
                "serve_log_file": serve_log_file,
                "updated_at": time.time(),
            }
        )
        write_status(status_path, status)
        serve_pid = container_exec_async(container_name, command, serve_log_file)
        status.update(
            {
                "serve_pid": serve_pid,
                "stage": "waiting_ready",
                "updated_at": time.time(),
            }
        )
        write_status(status_path, status)
        ready = wait_http_ready(port, int(params.get("ready_timeout") or 300))
        status.update({"serve_ready": ready, "updated_at": time.time()})
        if not ready:
            status.update({"success": False, "stage": "serve_ready_timeout"})
            write_status(status_path, status)
            container_terminate_pid(container_name, serve_pid)
            return
        ok, response = send_vllm_probe_request(
            port, model, params.get("request_payload")
        )
        time.sleep(float(params.get("post_request_wait_s") or 2))
        signature_content = read_container_file(container_name, signature_path)
        samples = [
            json.loads(line) for line in signature_content.splitlines() if line.strip()
        ]
        signature_meta_content = read_container_file(
            container_name, signature_meta_path
        )
        signature_meta = (
            json.loads(signature_meta_content) if signature_meta_content.strip() else {}
        )
        fallback_candidates = build_capture_fallback_candidates(params, signature_meta)
        container_terminate_pid(container_name, serve_pid)
        status.update(
            {
                "stage": "completed",
                "completed": True,
                "request_ok": ok,
                "request_response_preview": response,
                "samples": samples,
                "sample_count": len(samples),
                "signature_meta": signature_meta,
                "fallback_candidates": fallback_candidates if not samples else [],
                "diagnosis": (
                    "Wrappers were installed but not called. The request likely used a different backend, torch op, class method, or graph replay path."
                    if not samples and signature_meta.get("installed_wrappers")
                    else None
                ),
                "updated_at": time.time(),
            }
        )
        write_status(status_path, status)
    except Exception as exc:
        status = read_status(status_path)
        status.update(
            {
                "success": False,
                "stage": "failed",
                "error": str(exc),
                "updated_at": time.time(),
            }
        )
        write_status(status_path, status)
        try:
            if status.get("serve_pid"):
                container_terminate_pid(container_name, status["serve_pid"])
        except Exception:
            pass


def run_replay_fixture_capture_workflow(status_file: str, params: dict) -> None:
    status_path = Path(status_file)
    container_name = params["container_name"]
    model = params["model"]
    target_op = params["target_op"]
    port = int(params.get("serve_port") or 18091)
    container_workdir = params.get("container_workdir") or CONTAINER_HELPER_DIR
    fixture_path = params.get("fixture_path") or str(
        Path(container_workdir).parent
        / "kernel_lab_fixtures"
        / f"{slugify(target_op)}_{int(time.time())}.inputs.pt"
    )
    summary_path = params.get("summary_path") or str(
        Path(fixture_path).with_suffix(".summary.json")
    )
    serve_log_file = params.get("serve_log_file") or str(
        Path(container_workdir).parent
        / "kernel_lab_logs"
        / f"{slugify(target_op)}_fixture_serve.log"
    )
    serve_cfg = {
        "--host": "0.0.0.0",
        "--port": port,
        **(params.get("serve_cfg") or {}),
    }
    # Hard rule: replay fixture capture relies on Python hooks.
    serve_cfg["--enforce-eager"] = None
    if params.get("compilation_config"):
        serve_cfg["--compilation-config"] = json.dumps(params["compilation_config"])
    docker_client = get_docker_client()
    container = docker_client.containers.get(container_name)
    helper_dir = Path(container_workdir)
    try:
        put_container_file(
            container,
            str(helper_dir / "vaoforce_op_capture.py"),
            REPLAY_FIXTURE_CAPTURE_HELPER,
        )
        put_container_file(
            container, str(helper_dir / "sitecustomize.py"), SITE_CUSTOMIZE
        )
        command = (
            f"export PYTHONPATH={shlex.quote(str(helper_dir))}:$PYTHONPATH; "
            f"export VAOFORCE_FIXTURE_OP={shlex.quote(target_op)}; "
            f"export VAOFORCE_FIXTURE_TARGET_MODULE={shlex.quote(str(params.get('target_module') or ''))}; "
            f"export VAOFORCE_FIXTURE_TARGET_FUNCTION={shlex.quote(str(params.get('target_function') or ''))}; "
            f"export VAOFORCE_FIXTURE_OUTPUT={shlex.quote(fixture_path)}; "
            f"export VAOFORCE_FIXTURE_SUMMARY={shlex.quote(summary_path)}; "
            f"export VAOFORCE_FIXTURE_MAX_CALLS={int(params.get('max_calls') or 8)}; "
            f"export VAOFORCE_FIXTURE_INCLUDE_EXPECTED={1 if params.get('include_expected', True) else 0}; "
            f"export VAOFORCE_FIXTURE_CPU={1 if params.get('save_tensors_on_cpu', True) else 0}; "
            f"vllm serve {shlex.quote(model)} {build_cli_args(serve_cfg)}"
        )
        status = read_status(status_path)
        status.update(
            {
                "stage": "starting_serve",
                "command": command,
                "fixture_path": fixture_path,
                "summary_path": summary_path,
                "serve_log_file": serve_log_file,
                "updated_at": time.time(),
            }
        )
        write_status(status_path, status)
        serve_pid = container_exec_async(container_name, command, serve_log_file)
        status.update(
            {
                "serve_pid": serve_pid,
                "stage": "waiting_ready",
                "updated_at": time.time(),
            }
        )
        write_status(status_path, status)
        ready = wait_http_ready(port, int(params.get("ready_timeout") or 300))
        status.update({"serve_ready": ready, "updated_at": time.time()})
        if not ready:
            status.update({"success": False, "stage": "serve_ready_timeout"})
            write_status(status_path, status)
            container_terminate_pid(container_name, serve_pid)
            return
        ok, response = send_vllm_probe_request(
            port, model, params.get("request_payload")
        )
        time.sleep(float(params.get("post_request_wait_s") or 2))
        summary_text = read_container_file(container_name, summary_path)
        fixture_summary = json.loads(summary_text) if summary_text.strip() else None
        container_terminate_pid(container_name, serve_pid)
        status.update(
            {
                "stage": "completed",
                "completed": True,
                "request_ok": ok,
                "request_response_preview": response,
                "fixture_captured": bool(fixture_summary),
                "fixture_summary": fixture_summary,
                "updated_at": time.time(),
            }
        )
        write_status(status_path, status)
    except Exception as exc:
        status = read_status(status_path)
        status.update(
            {
                "success": False,
                "stage": "failed",
                "error": str(exc),
                "updated_at": time.time(),
            }
        )
        write_status(status_path, status)
        try:
            if status.get("serve_pid"):
                container_terminate_pid(container_name, status["serve_pid"])
        except Exception:
            pass


def search_vllm_wrappers_in_container(
    container_name: str,
    vllm_repo_path: str | None,
    template: str,
    kernel_name: str,
    container_workdir: str = CONTAINER_HELPER_DIR,
) -> tuple[dict, list[dict], list[dict]]:
    terms = sorted(
        set(SUPPORTED_TEMPLATES.get(template, {}).get("terms", []) + [kernel_name])
    )
    docker_client = get_docker_client()
    container = docker_client.containers.get(container_name)
    helper_path = str(Path(container_workdir) / "search_vllm_wrappers.py")
    put_container_file(container, helper_path, SEARCH_VLLM_WRAPPERS_HELPER)

    command = (
        "python3 "
        + shlex.quote(helper_path)
        + " --terms-json "
        + shlex.quote(json.dumps(terms))
    )
    if vllm_repo_path:
        command += " --vllm-repo " + shlex.quote(vllm_repo_path)
    result = container.exec_run(f"bash -lc {shlex.quote(command)}")
    output = getattr(result, "output", b"").decode("utf-8", errors="replace").strip()
    if getattr(result, "exit_code", 1) != 0:
        raise RuntimeError(
            output or f"Failed to search vLLM source in container {container_name}"
        )
    payload = json.loads(output or "{}")
    vllm_info = {
        "repo_path": payload.get("repo_path") or "",
        "package_path": payload.get("package_path"),
        "distribution": payload.get("distribution"),
        "imported_paths": payload.get("imported_paths") or {},
        "resolved_by": payload.get("resolved_by"),
        "search_method": payload.get("search_method"),
    }
    return (
        vllm_info,
        payload.get("matches") or [],
        payload.get("implementation_matches") or [],
    )


def search_vllm_symbols_in_container(
    container_name: str,
    vllm_repo_path: str | None,
    kernel_name: str,
    container_workdir: str = CONTAINER_HELPER_DIR,
) -> tuple[dict, list[dict], list[dict]]:
    docker_client = get_docker_client()
    container = docker_client.containers.get(container_name)
    helper_path = str(Path(container_workdir) / "search_vllm_wrappers.py")
    put_container_file(container, helper_path, SEARCH_VLLM_WRAPPERS_HELPER)
    command = (
        "python3 "
        + shlex.quote(helper_path)
        + " --terms-json "
        + shlex.quote(json.dumps([kernel_name]))
    )
    if vllm_repo_path:
        command += " --vllm-repo " + shlex.quote(vllm_repo_path)
    result = container.exec_run(f"bash -lc {shlex.quote(command)}")
    output = getattr(result, "output", b"").decode("utf-8", errors="replace").strip()
    if getattr(result, "exit_code", 1) != 0:
        raise RuntimeError(
            output or f"Failed to search vLLM source in container {container_name}"
        )
    payload = json.loads(output or "{}")
    vllm_info = {
        "repo_path": payload.get("repo_path") or "",
        "package_path": payload.get("package_path"),
        "distribution": payload.get("distribution"),
        "imported_paths": payload.get("imported_paths") or {},
        "resolved_by": payload.get("resolved_by"),
        "search_method": payload.get("search_method"),
    }
    return (
        vllm_info,
        payload.get("matches") or [],
        payload.get("implementation_matches") or [],
    )


def parse_shape_text(value: str) -> list[int] | None:
    if not value:
        return None
    match = re.search(r"\[([0-9,\s]+)\]", value)
    if not match:
        return None
    dims = [int(part.strip()) for part in match.group(1).split(",") if part.strip()]
    return dims or None


def shape_for_template(template: str, dims: list[int]) -> dict:
    if template == "rms_norm":
        return {"x": dims}
    if template == "silu_and_mul":
        return {"x": dims, "gate": dims}
    if template == "rotary_embedding":
        if len(dims) >= 3:
            q = dims
        elif len(dims) == 2:
            q = [dims[0], 1, dims[1]]
        else:
            q = [dims[0], 1, 1]
        return {"q": q, "k": q, "positions": [q[0]]}
    return {}


def infer_shape_from_tracelens_csv(
    csv_dir: str | None, template: str, kernel_name: str
) -> tuple[dict | None, str | None]:
    if not csv_dir:
        return None, None
    root = Path(csv_dir)
    if not root.exists():
        return None, f"TraceLens CSV directory does not exist: {csv_dir}"
    terms = [
        kernel_name.lower(),
        *[term.lower() for term in SUPPORTED_TEMPLATES[template]["terms"]],
    ]
    for csv_path in sorted(root.rglob("*.csv")):
        try:
            with csv_path.open(newline="", encoding="utf-8", errors="ignore") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    haystack = " ".join(
                        str(value or "") for value in row.values()
                    ).lower()
                    if not any(term in haystack for term in terms):
                        continue
                    for key, value in row.items():
                        lowered_key = (key or "").lower()
                        if "input" in lowered_key and (
                            "dim" in lowered_key or "shape" in lowered_key
                        ):
                            dims = parse_shape_text(str(value or ""))
                            if dims:
                                return (
                                    shape_for_template(template, dims),
                                    f"{csv_path}:{reader.line_num}",
                                )
        except OSError:
            continue
    return None, None


def load_trace_events(trace_path: str) -> list[dict]:
    path = Path(trace_path)
    if str(path).endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as handle:
            data = json.load(handle)
    else:
        data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    if isinstance(data, dict):
        events = data.get("traceEvents") or []
    elif isinstance(data, list):
        events = data
    else:
        events = []
    return [event for event in events if isinstance(event, dict)]


def infer_shape_from_trace(
    trace_path: str | None, template: str, kernel_name: str
) -> tuple[dict | None, str | None]:
    if not trace_path:
        return None, None
    try:
        events = load_trace_events(trace_path)
    except Exception as exc:
        return None, f"Failed to read trace_path: {exc}"
    terms = [
        kernel_name.lower(),
        *[term.lower() for term in SUPPORTED_TEMPLATES[template]["terms"]],
    ]
    fallback_dims = None
    for event in events:
        args = event.get("args") or {}
        input_dims = (
            args.get("Input Dims") or args.get("input_dims") or args.get("Input shapes")
        )
        if not input_dims:
            continue
        dims = None
        if isinstance(input_dims, list) and input_dims:
            first = input_dims[0]
            if isinstance(first, list):
                dims = [int(x) for x in first if isinstance(x, int)]
            elif all(isinstance(x, int) for x in input_dims):
                dims = [int(x) for x in input_dims]
        elif isinstance(input_dims, str):
            dims = parse_shape_text(input_dims)
        if not dims:
            continue
        fallback_dims = fallback_dims or dims
        haystack = f"{event.get('name', '')} {event.get('cat', '')}".lower()
        if any(term in haystack for term in terms):
            return (
                shape_for_template(template, dims),
                f"{trace_path}:{event.get('name', '')}",
            )
    if fallback_dims:
        return (
            shape_for_template(template, fallback_dims),
            f"{trace_path}:first Input Dims fallback",
        )
    return None, None


def read_container_text(container_name: str, path: str) -> str:
    docker_client = get_docker_client()
    container = docker_client.containers.get(container_name)
    result = container.exec_run(f"bash -lc {shlex.quote('cat ' + shlex.quote(path))}")
    output = getattr(result, "output", b"").decode("utf-8", errors="replace")
    if getattr(result, "exit_code", 1) != 0:
        raise RuntimeError(
            output.strip() or f"Failed to read {path} in {container_name}"
        )
    return output


def infer_shape_from_model_config(
    model_config_path: str | None,
    template: str,
    num_tokens: int,
    container_name: str | None = None,
) -> tuple[dict | None, str | None]:
    if not model_config_path:
        return None, None
    try:
        if container_name:
            raw = read_container_text(container_name, model_config_path)
        else:
            raw = Path(model_config_path).read_text(encoding="utf-8")
        config = json.loads(raw)
    except Exception as exc:
        return None, f"Failed to read model_config_path: {exc}"
    hidden = int(config.get("hidden_size") or config.get("n_embd") or 0)
    intermediate = int(
        config.get("intermediate_size")
        or config.get("ffn_hidden_size")
        or hidden * 4
        or 0
    )
    heads = int(config.get("num_attention_heads") or config.get("n_head") or 1)
    kv_heads = int(config.get("num_key_value_heads") or heads)
    head_dim = int(config.get("head_dim") or (hidden // heads if heads else 0))
    if template == "rms_norm" and hidden:
        return {"x": [num_tokens, hidden]}, model_config_path
    if template == "silu_and_mul" and intermediate:
        return {
            "x": [num_tokens, intermediate],
            "gate": [num_tokens, intermediate],
        }, model_config_path
    if template == "rotary_embedding" and head_dim:
        return {
            "q": [num_tokens, heads, head_dim],
            "k": [num_tokens, kv_heads, head_dim],
            "positions": [num_tokens],
        }, model_config_path
    return None, f"Model config missing required dimensions for {template}"


def infer_shape(
    params: dict, template: str, kernel_name: str, container_name: str | None
) -> tuple[dict | None, list[str]]:
    reasons = []
    if params.get("shape"):
        reasons.append("shape provided by caller")
        return params["shape"], reasons
    shape, reason = infer_shape_from_tracelens_csv(
        params.get("tracelens_csv_dir"), template, kernel_name
    )
    if shape:
        reasons.append(f"shape inferred from TraceLens CSV: {reason}")
        return shape, reasons
    if reason:
        reasons.append(reason)
    shape, reason = infer_shape_from_trace(
        params.get("trace_path"), template, kernel_name
    )
    if shape:
        reasons.append(f"shape inferred from torch profiler trace: {reason}")
        return shape, reasons
    if reason:
        reasons.append(reason)
    shape, reason = infer_shape_from_model_config(
        params.get("model_config_path"),
        template,
        int(params.get("num_tokens") or 2048),
        container_name=container_name,
    )
    if shape:
        reasons.append(f"shape inferred from model config: {reason}")
        return shape, reasons
    if reason:
        reasons.append(reason)
    if params.get("allow_synthetic_shape"):
        reasons.append("shape fell back to template synthetic default")
        return SUPPORTED_TEMPLATES[template]["default_shape"], reasons
    return None, reasons


def parameter_analysis_for_template(template: str) -> list[dict]:
    if template == "rms_norm":
        return [
            {
                "name": "x",
                "kind": "tensor",
                "meaning": "Activation tensor to normalize over the last hidden dimension.",
                "why_capture": "Need real token count, hidden size, dtype, stride, and device to reproduce memory access and vectorization.",
            },
            {
                "name": "weight",
                "kind": "tensor",
                "meaning": "Learned scale vector with length equal to hidden size.",
                "why_capture": "Need dtype, shape, and contiguity because custom kernels may assume packed contiguous weights.",
            },
            {
                "name": "eps",
                "kind": "scalar",
                "meaning": "Numerical stability epsilon used in rsqrt(mean(x^2)+eps).",
                "why_capture": "Correctness baseline must match vLLM's exact epsilon.",
            },
        ]
    if template == "silu_and_mul":
        return [
            {
                "name": "x",
                "kind": "tensor",
                "meaning": "Activation input passed through SiLU.",
                "why_capture": "Need real shape, dtype, and stride for memory bandwidth and fusion benchmark fidelity.",
            },
            {
                "name": "gate",
                "kind": "tensor",
                "meaning": "Gate/up tensor multiplied with silu(x).",
                "why_capture": "Need shape and layout to reproduce the fused elementwise operation.",
            },
        ]
    if template == "rotary_embedding":
        return [
            {
                "name": "q",
                "kind": "tensor",
                "meaning": "Query tensor to receive rotary positional embedding.",
                "why_capture": "Need [tokens, heads, head_dim], dtype, stride, and layout.",
            },
            {
                "name": "k",
                "kind": "tensor",
                "meaning": "Key tensor to receive rotary positional embedding.",
                "why_capture": "Need [tokens, kv_heads, head_dim], dtype, stride, and layout.",
            },
            {
                "name": "positions",
                "kind": "tensor",
                "meaning": "Token positions used to select sinusoidal rotation.",
                "why_capture": "Need shape, dtype, and range because rotary kernels may specialize on position format.",
            },
        ]
    return []


def build_signature_capture_next_action(report: dict) -> dict | None:
    container_name = report.get("source", {}).get("container_name")
    if not container_name:
        return None
    target_op = report.get("semantic_template") or report.get("kernel_name")
    return {
        "type": "confirmation",
        "tool_name": "capture_vllm_op_signature",
        "summary": (
            f"Capture real runtime parameter shapes/dtypes/strides for `{target_op}` "
            "by launching a temporary vLLM serve in the same container?"
        ),
        "parameters": {
            "container_name": container_name,
            "target_op": target_op,
            "model": "<model path required>",
            "serve_port": 18090,
            "max_calls": 8,
        },
        "instructions": (
            "Ask the user to confirm the model path and serve settings. After capture, "
            "use the returned samples to refine op_spec.json before creating the workspace."
        ),
    }


def write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def call_analysis_category(name: str) -> str:
    lowered = name.lower()
    if any(
        term in lowered
        for term in [
            "size",
            "stride",
            "is_contiguous",
            "valueerror",
            "notimplementederror",
        ]
    ):
        return "Shape, Layout, And Validity Checks"
    if any(
        term in lowered
        for term in ["get_config", "_get_config", "moeactivation", "functools.partial"]
    ):
        return "Kernel Configuration Selection"
    if any(term in lowered for term in ["torch.empty", "empty_like", ".view", "max"]):
        return "Buffer Allocation And Tensor Layout"
    if any(term in lowered for term in ["prepare_expert_assignment", "topk"]):
        return "Expert Routing Preparation"
    if any(
        term in lowered
        for term in ["quantize", "adjust_n_for_activation", "fusedmoe", "moe"]
    ):
        return "MoE Kernel Input Preparation"
    return "Other Wrapper Work"


def grouped_call_analysis(calls: list[dict]) -> list[tuple[str, list[dict]]]:
    groups: dict[str, list[dict]] = {}
    for call in calls:
        groups.setdefault(call_analysis_category(call.get("name", "")), []).append(call)
    order = [
        "Shape, Layout, And Validity Checks",
        "Kernel Configuration Selection",
        "Buffer Allocation And Tensor Layout",
        "Expert Routing Preparation",
        "MoE Kernel Input Preparation",
        "Other Wrapper Work",
    ]
    return [(name, groups[name]) for name in order if groups.get(name)]


def group_meaning(category: str) -> str:
    meanings = {
        "Shape, Layout, And Validity Checks": (
            "The wrapper proves that tensor shapes, strides, and supported modes match the fused kernel contract. "
            "These checks decide whether the fast path is legal and prevent invalid pointer/layout assumptions."
        ),
        "Kernel Configuration Selection": (
            "These calls choose dtype, quantization mode, activation type, and tuned kernel parameters. "
            "They affect which MoE implementation runs and how much workspace/output storage is needed."
        ),
        "Buffer Allocation And Tensor Layout": (
            "These calls allocate outputs/workspaces and reshape tensors into the layout expected by the kernel. "
            "They are not the main compute kernel, but allocation or layout conversion can affect latency."
        ),
        "Expert Routing Preparation": (
            "These calls transform router top-k outputs into token-to-expert metadata. "
            "For MoE, this routing setup determines grouping, sorting, and the work each expert receives."
        ),
        "MoE Kernel Input Preparation": (
            "These calls prepare hidden states or expert dimensions for the fused MoE compute path, "
            "including quantization and activation-related dimension adjustment."
        ),
        "Other Wrapper Work": (
            "Additional Python wrapper work around the target call. Inspect if it appears on the hot path or repeats per token."
        ),
    }
    return meanings.get(category, "")


def inputs_template() -> str:
    return """import json
from pathlib import Path

import torch


SPEC_PATH = Path(__file__).with_name("op_spec.json")


def load_spec() -> dict:
    return json.loads(SPEC_PATH.read_text(encoding="utf-8"))


def dtype_from_spec(spec: dict) -> torch.dtype:
    name = spec.get("dtype", "float32").lower()
    if name in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if name in {"fp16", "float16", "half"}:
        return torch.float16
    if name in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"Unsupported dtype: {name}")


def make_inputs(seed: int = 0) -> dict[str, torch.Tensor]:
    spec = load_spec()
    device = torch.device(spec.get("device", "cuda"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA/ROCm torch device requested but unavailable")
    dtype = dtype_from_spec(spec)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    shape = spec["shape"]
    op = spec["semantic_template"]
    if op == "rms_norm":
        x = torch.randn(tuple(shape["x"]), device=device, dtype=dtype, generator=generator)
        weight = torch.randn((shape["x"][-1],), device=device, dtype=dtype, generator=generator)
        return {"x": x.contiguous(), "weight": weight.contiguous(), "eps": float(spec.get("params", {}).get("eps", 1e-6))}
    if op == "silu_and_mul":
        x = torch.randn(tuple(shape["x"]), device=device, dtype=dtype, generator=generator)
        gate = torch.randn(tuple(shape["gate"]), device=device, dtype=dtype, generator=generator)
        return {"x": x.contiguous(), "gate": gate.contiguous()}
    if op == "rotary_embedding":
        q = torch.randn(tuple(shape["q"]), device=device, dtype=dtype, generator=generator)
        k = torch.randn(tuple(shape["k"]), device=device, dtype=dtype, generator=generator)
        positions = torch.arange(shape["positions"][0], device=device, dtype=torch.long)
        return {"q": q.contiguous(), "k": k.contiguous(), "positions": positions}
    raise ValueError(f"Unsupported op template: {op}")
"""


def baseline_template(template: str) -> str:
    return """from baseline_op import reference_kernel


__all__ = ["reference_kernel"]
"""


def baseline_op_template(template: str) -> str:
    if template == "rms_norm":
        body = """import torch


def reference_kernel(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    variance = x.float().pow(2).mean(dim=-1, keepdim=True)
    y = x.float() * torch.rsqrt(variance + eps)
    return (y * weight.float()).to(dtype=x.dtype)
"""
    elif template == "silu_and_mul":
        body = """import torch


def reference_kernel(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.silu(x) * gate
"""
    elif template == "rotary_embedding":
        body = """import torch


def reference_kernel(q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Minimal placeholder reference for workspace creation.
    # Replace with the exact vLLM rotary implementation before optimizing.
    del positions
    return q, k
"""
    else:
        raise ValueError(f"Unsupported template: {template}")

    return body + """

def main() -> int:
    from inputs import make_inputs

    inputs = make_inputs(seed=123)
    with torch.inference_mode():
        output = reference_kernel(**inputs)
        values = output if isinstance(output, tuple) else (output,)
        if any(value.is_cuda for value in values):
            torch.cuda.synchronize()
    print({"ok": True, "output_shapes": [list(value.shape) for value in values]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
"""


def candidate_template() -> str:
    return """from baseline import reference_kernel


def candidate_kernel(**kwargs):
    # Replace this placeholder with Triton/HIP/ASM implementation.
    return reference_kernel(**kwargs)
"""


def test_template() -> str:
    return """import torch

from baseline import reference_kernel
from candidates.candidate import candidate_kernel
from inputs import load_spec, make_inputs


def flatten(value):
    if isinstance(value, tuple):
        return value
    return (value,)


def main() -> int:
    spec = load_spec()
    inputs = make_inputs(seed=123)
    with torch.inference_mode():
        expected = flatten(reference_kernel(**inputs))
        actual = flatten(candidate_kernel(**inputs))
        if any(t.is_cuda for t in expected + actual):
            torch.cuda.synchronize()
    atol = float(spec["tolerance"]["atol"])
    rtol = float(spec["tolerance"]["rtol"])
    ok = len(expected) == len(actual) and all(torch.allclose(a, e, atol=atol, rtol=rtol) for a, e in zip(actual, expected))
    max_error = max((a.float() - e.float()).abs().max().item() for a, e in zip(actual, expected))
    print({"correct": ok, "max_abs_error": max_error, "atol": atol, "rtol": rtol})
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
"""


def benchmark_template() -> str:
    return """import json
import time
from pathlib import Path
from statistics import median

import torch

from baseline import reference_kernel
from candidates.candidate import candidate_kernel
from inputs import load_spec, make_inputs


def sync(values):
    flat = values if isinstance(values, tuple) else (values,)
    if any(isinstance(v, torch.Tensor) and v.is_cuda for v in flat):
        torch.cuda.synchronize()


def run_once(fn, inputs):
    return fn(**inputs)


def bench(fn, inputs, warmup, repeats):
    with torch.inference_mode():
        for _ in range(warmup):
            sync(run_once(fn, inputs))
        if any(t.is_cuda for t in inputs.values() if isinstance(t, torch.Tensor)):
            times = []
            for _ in range(repeats):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                out = run_once(fn, inputs)
                end.record()
                sync(out)
                times.append(start.elapsed_time(end))
        else:
            times = []
            for _ in range(repeats):
                start = time.perf_counter()
                sync(run_once(fn, inputs))
                times.append((time.perf_counter() - start) * 1000)
    return {"median_ms": median(times), "min_ms": min(times), "max_ms": max(times), "repeats": repeats}


def main():
    spec = load_spec()
    inputs = make_inputs(seed=123)
    warmup = int(spec["benchmark"]["warmup"])
    repeats = int(spec["benchmark"]["repeats"])
    baseline = bench(reference_kernel, inputs, warmup, repeats)
    candidate = bench(candidate_kernel, inputs, warmup, repeats)
    speedup = baseline["median_ms"] / candidate["median_ms"] if candidate["median_ms"] else 0.0
    result = {"kernel_id": spec["kernel_id"], "baseline": baseline, "candidate": candidate, "speedup": speedup}
    Path("results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
"""


def readme_template() -> str:
    return """# Extracted vLLM Custom Op Workspace

This workspace was generated by `extract_vllm_custom_op_candidate`.

## Files

- `op_spec.json`: trace-derived operation facts and wrapper matches.
- `baseline_op.py`: standalone trusted PyTorch reference implementation.
- `baseline.py`: compatibility re-export of `reference_kernel`.
- `inputs.py`: deterministic synthetic input generation.
- `test_correctness.py`: candidate-vs-reference correctness check.
- `benchmark.py`: baseline/candidate timing harness.
- `candidates/candidate.py`: placeholder implementation for an agent to replace.

## Commands

```bash
python baseline_op.py
python test_correctness.py
python benchmark.py
```

For profiling just the baseline op:

```bash
rocprofv3 --hip-trace --kernel-trace --output-format csv -d ./rocprof_baseline -- python baseline_op.py
```

Do not patch vLLM directly until a candidate is correct and measurably faster.
"""


def build_op_report(params: dict) -> tuple[dict | None, dict | None]:
    container_name = params.get("container_name")
    vllm_repo_param = params.get("vllm_repo_path")
    vllm_repo = Path(vllm_repo_param) if vllm_repo_param else None
    if not container_name:
        if not vllm_repo:
            return None, {
                "success": False,
                "error": "Provide either container_name or vllm_repo_path.",
            }
        try:
            repo_exists = vllm_repo.exists()
        except OSError:
            repo_exists = False
        if not repo_exists:
            return None, {
                "success": False,
                "error": f"vllm_repo_path does not exist: {vllm_repo}",
            }

    kernel_name = params["kernel_name"]
    template = infer_template(kernel_name, params.get("semantic_template"))
    if not template:
        return None, {
            "success": False,
            "error": f"Unsupported or unknown kernel template for {kernel_name}",
            "supported_templates": sorted(SUPPORTED_TEMPLATES),
        }

    shape, shape_inference = infer_shape(params, template, kernel_name, container_name)
    try:
        if container_name:
            vllm_info, wrapper_matches, implementation_matches = (
                search_vllm_wrappers_in_container(
                    container_name,
                    vllm_repo_param,
                    template,
                    kernel_name,
                    params.get("container_workdir") or CONTAINER_HELPER_DIR,
                )
            )
        else:
            vllm_info = {
                "repo_path": str(vllm_repo),
                "package_path": str(vllm_repo / "vllm"),
                "distribution": None,
                "imported_paths": {},
                "resolved_by": "host_path",
                "search_method": "host_ast",
            }
            wrapper_matches = search_vllm_wrappers(vllm_repo, template, kernel_name)
            implementation_matches = []
    except Exception as exc:
        return None, {"success": False, "error": str(exc)}

    report = {
        "schema_version": 1,
        "kernel_id": f"{slugify(template)}_{slugify(kernel_name)}",
        "kernel_name": kernel_name,
        "semantic_template": template,
        "dtype": params.get("dtype") or "bfloat16",
        "device": params.get("device") or "cuda",
        "shape": shape,
        "shape_inference": shape_inference,
        "parameter_analysis": parameter_analysis_for_template(template),
        "source": {
            "kind": "vllm_custom_op",
            "vllm_repo_path": vllm_info["repo_path"],
            "vllm_package": vllm_info,
            "container_name": container_name,
            "trace_path": params.get("trace_path"),
            "rank": params.get("rank"),
            "evidence": params.get("source_evidence") or {},
            "wrapper_matches": wrapper_matches,
            "implementation_matches": implementation_matches,
        },
        "tolerance": {"atol": 1e-3, "rtol": 1e-3},
        "benchmark": {"warmup": 25, "repeats": 100},
        "runtime_signature_capture": {
            "recommended": True,
            "reason": "Static trace/config inference may miss real dtype, stride, device, scalar values, and layout-specific behavior.",
            "next_action": None,
        },
    }
    report["runtime_signature_capture"]["next_action"] = (
        build_signature_capture_next_action(report)
    )
    return report, None


def op_report_markdown(report: dict) -> str:
    matches = report.get("source", {}).get("wrapper_matches", [])
    implementation_matches = report.get("source", {}).get("implementation_matches", [])
    lines = [
        f"# vLLM Custom Op Report: `{report.get('kernel_name')}`",
        "",
        f"- Template: `{report.get('semantic_template')}`",
        f"- vLLM repo: `{report.get('source', {}).get('vllm_repo_path')}`",
        f"- Container: `{report.get('source', {}).get('container_name')}`",
        f"- Shape: `{json.dumps(report.get('shape'), ensure_ascii=False)}`",
        f"- Shape inference: `{'; '.join(report.get('shape_inference') or [])}`",
        "",
        "## Parameter Analysis",
    ]
    params = report.get("parameter_analysis") or []
    if not params:
        lines.append("No parameter analysis template is available for this op.")
    for param in params:
        lines.extend(
            [
                f"- `{param.get('name')}` ({param.get('kind')}): {param.get('meaning')}",
                f"  - Runtime capture value: {param.get('why_capture')}",
            ]
        )
    capture = report.get("runtime_signature_capture") or {}
    if capture.get("recommended"):
        lines.extend(
            [
                "",
                "## Runtime Signature Capture Recommendation",
                "",
                capture.get("reason", ""),
            ]
        )
        next_action = capture.get("next_action")
        if next_action:
            lines.extend(
                [
                    "",
                    f"- Suggested tool: `{next_action.get('tool_name')}`",
                    f"- Summary: {next_action.get('summary')}",
                ]
            )
    lines.extend(
        [
            "",
            "## Wrapper Matches",
        ]
    )
    if not matches:
        lines.append("No wrapper matches found.")
    for match in matches[:10]:
        all_calls = match.get("enclosing_calls") or []
        call_names = " ".join(call.get("name", "") for call in all_calls).lower()
        if any(term in call_names for term in ["moe", "topk", "expert", "quantize"]):
            lines.extend(
                [
                    "",
                    "### Operator-Level Interpretation",
                    "",
                    (
                        "This wrapper appears to be a fused MoE preparation path. The Python side is not only "
                        "calling a kernel; it validates expert weight/hidden-state shapes, selects activation and "
                        "quantization config, allocates output/workspace tensors, prepares token-to-expert routing, "
                        "and only then reaches the low-level MoE compute path. For performance work, separate "
                        "Python-side routing/allocation/quantization overhead from the actual fused expert GEMM kernel."
                    ),
                ]
            )
        lines.extend(
            [
                "",
                f"### `{match.get('path')}:{match.get('line')}`",
                "",
                f"- Kind: `{match.get('kind')}`",
                f"- Qualified name: `{match.get('qualified_name')}`",
                f"- Purpose: {match.get('purpose')}",
                f"- Enclosing function: `{match.get('enclosing_function')}`",
                "",
                "```python",
                match.get("context", ""),
                "```",
            ]
        )
        pre_calls = match.get("pre_kernel_work") or []
        if pre_calls:
            lines.extend(["", "#### Pre-call Preparation Summary"])
            for category, category_calls in grouped_call_analysis(pre_calls):
                names = ", ".join(
                    f"`{call.get('name')}`@{call.get('line')}"
                    for call in category_calls[:6]
                )
                more = (
                    f" (+{len(category_calls) - 6} more)"
                    if len(category_calls) > 6
                    else ""
                )
                lines.extend(
                    [
                        f"- **{category}**: {group_meaning(category)}",
                        f"  - Evidence: {names}{more}",
                    ]
                )
        calls = match.get("enclosing_calls") or []
        if calls:
            lines.extend(["", "#### Enclosing Function Semantic Analysis"])
            for category, category_calls in grouped_call_analysis(calls):
                lines.extend(["", f"##### {category}", "", group_meaning(category), ""])
                for call in category_calls[:8]:
                    lines.append(
                        f"- `{call.get('name')}` at line {call.get('line')}: {call.get('purpose')}"
                    )
                if len(category_calls) > 8:
                    lines.append(
                        f"- ... {len(category_calls) - 8} additional calls in this category omitted from the main report."
                    )

            lines.extend(["", "#### Raw Call Location Appendix"])
            raw_locations = ", ".join(
                f"`{call.get('name')}`:{call.get('line')}" for call in calls[:12]
            )
            if len(calls) > 12:
                raw_locations += f", ... +{len(calls) - 12} more"
            lines.append(raw_locations)

    lines.extend(["", "## Candidate Native/Triton Implementation Matches"])
    if not implementation_matches:
        lines.append(
            "No implementation matches found in common vLLM native/Triton search roots."
        )
    for match in implementation_matches[:20]:
        lines.extend(
            [
                "",
                f"### `{match.get('path')}:{match.get('line')}`",
                "",
                f"- Purpose: {match.get('purpose')}",
                "",
                "```",
                match.get("context", ""),
                "```",
            ]
        )
    return "\n".join(lines) + "\n"


def write_op_report(report: dict, output_root: str | None = None) -> Path:
    root = Path(output_root or (vaoforce_home() / "kernel_lab_reports"))
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    report_dir = (
        root
        / f"{slugify(report['semantic_template'])}_{slugify(report['kernel_name'])}_{timestamp}"
    )
    report_dir.mkdir(parents=True, exist_ok=True)
    write(report_dir / "op_report.json", json.dumps(report, indent=2))
    write(report_dir / "op_report.md", op_report_markdown(report))
    return report_dir / "op_report.json"


def analyze_vllm_kernel_implementation(params, **kwargs):
    del kwargs
    container_name = params.get("container_name")
    kernel_name = params.get("kernel_name")
    if not container_name:
        return json.dumps(
            {"success": False, "error": "Missing required parameter: container_name"}
        )
    if not kernel_name:
        return json.dumps(
            {"success": False, "error": "Missing required parameter: kernel_name"}
        )
    try:
        vllm_info, wrapper_matches, implementation_matches = (
            search_vllm_symbols_in_container(
                container_name,
                params.get("vllm_repo_path"),
                kernel_name,
                params.get("container_workdir") or CONTAINER_HELPER_DIR,
            )
        )
    except Exception as exc:
        return json.dumps({"success": False, "error": str(exc)})
    semantic_template = infer_template(kernel_name)
    report = {
        "schema_version": 1,
        "kernel_id": slugify(kernel_name),
        "kernel_name": kernel_name,
        "semantic_template": semantic_template or kernel_name,
        "shape": None,
        "shape_inference": [],
        "parameter_analysis": parameter_analysis_for_template(semantic_template or ""),
        "source": {
            "kind": "vllm_kernel_implementation",
            "vllm_repo_path": vllm_info["repo_path"],
            "vllm_package": vllm_info,
            "container_name": container_name,
            "wrapper_matches": wrapper_matches,
            "implementation_matches": implementation_matches,
        },
        "runtime_signature_capture": {
            "recommended": True,
            "reason": "Direct source analysis cannot guarantee real runtime shapes/dtypes/strides.",
            "next_action": build_signature_capture_next_action(
                {
                    "kernel_name": kernel_name,
                    "semantic_template": semantic_template or kernel_name,
                    "source": {"container_name": container_name},
                }
            ),
        },
    }
    report_path = write_op_report(report, params.get("output_root"))
    return json.dumps(
        {
            "success": True,
            "kernel_name": kernel_name,
            "op_report": report,
            "op_report_path": str(report_path),
            "op_report_md": str(report_path.with_suffix(".md")),
            "wrapper_matches": wrapper_matches[:10],
            "implementation_matches": implementation_matches[:20],
            "next_action": report["runtime_signature_capture"]["next_action"],
        },
        ensure_ascii=False,
    )


def shape_missing_response(
    report: dict, shape_inference: list[str] | None = None
) -> dict:
    return {
        "success": False,
        "error": "Unable to infer shape for kernel lab baseline.",
        "op_report": report,
        "shape_inference": (
            shape_inference
            if shape_inference is not None
            else report.get("shape_inference", [])
        ),
        "next_action": {
            "summary": (
                "Shape is required to generate a reproducible baseline. "
                "Provide trace_path, tracelens_csv_dir, model_config_path, "
                "or set allow_synthetic_shape=true for a low-confidence demo shape."
            ),
            "accepted_inputs": [
                "shape",
                "trace_path with record_shapes=True",
                "tracelens_csv_dir containing Input Dims / shape columns",
                "model_config_path",
                "allow_synthetic_shape=true",
            ],
        },
    }


def create_workspace_from_report(report: dict, params: dict) -> dict:
    template = report["semantic_template"]
    kernel_name = report["kernel_name"]
    if params.get("shape"):
        report["shape"] = params["shape"]
        report.setdefault("shape_inference", []).append(
            "shape provided during workspace creation"
        )
    if params.get("dtype"):
        report["dtype"] = params["dtype"]
    if params.get("device"):
        report["device"] = params["device"]
    if not report.get("shape"):
        if params.get("allow_synthetic_shape"):
            report["shape"] = SUPPORTED_TEMPLATES[template]["default_shape"]
            report.setdefault("shape_inference", []).append(
                "shape fell back to template synthetic default"
            )
        else:
            return shape_missing_response(report)

    output_root = Path(params.get("output_root") or (vaoforce_home() / "kernel_lab"))
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    workspace = output_root / f"{slugify(template)}_{slugify(kernel_name)}_{timestamp}"
    candidates_dir = workspace / "candidates"
    candidates_dir.mkdir(parents=True, exist_ok=True)

    op_spec = dict(report)
    op_spec.setdefault("kernel_id", f"{slugify(template)}_{slugify(kernel_name)}")
    op_spec.setdefault("tolerance", {"atol": 1e-3, "rtol": 1e-3})
    op_spec.setdefault("benchmark", {"warmup": 25, "repeats": 100})
    op_spec["params"] = (
        {"eps": 1e-6} if template == "rms_norm" else report.get("params", {})
    )
    write(workspace / "op_spec.json", json.dumps(op_spec, indent=2))
    write(workspace / "inputs.py", inputs_template())
    write(workspace / "baseline_op.py", baseline_op_template(template))
    write(workspace / "baseline.py", baseline_template(template))
    write(candidates_dir / "__init__.py", "")
    write(candidates_dir / "candidate.py", candidate_template())
    write(workspace / "test_correctness.py", test_template())
    write(workspace / "benchmark.py", benchmark_template())
    write(workspace / "README.md", readme_template())

    return {
        "success": True,
        "workspace": str(workspace),
        "semantic_template": template,
        "wrapper_matches": report.get("source", {}).get("wrapper_matches", [])[:10],
        "files": sorted(str(path) for path in workspace.rglob("*") if path.is_file()),
        "next_steps": [
            "Review op_spec.json and baseline.py for semantic accuracy.",
            "Run python test_correctness.py from the workspace.",
            "Replace candidates/candidate.py with an optimized implementation.",
            "Run python benchmark.py and compare results.json.",
        ],
    }


def analyze_vllm_custom_op(params, **kwargs):
    del kwargs
    try:
        report, error = build_op_report(params)
    except KeyError as exc:
        return json.dumps(
            {"success": False, "error": f"Missing required parameter: {exc.args[0]}"}
        )
    if error:
        return json.dumps(error, ensure_ascii=False)
    report_path = write_op_report(report, params.get("output_root"))
    return json.dumps(
        {
            "success": True,
            "op_report": report,
            "op_report_path": str(report_path),
            "op_report_md": str(report_path.with_suffix(".md")),
            "wrapper_matches": report.get("source", {}).get("wrapper_matches", [])[:10],
            "shape_inference": report.get("shape_inference", []),
            "shape_available": bool(report.get("shape")),
            "parameter_analysis": report.get("parameter_analysis", []),
            "runtime_signature_capture": report.get("runtime_signature_capture"),
            "next_action": (report.get("runtime_signature_capture") or {}).get(
                "next_action"
            ),
        },
        ensure_ascii=False,
    )


def hotspot_text_from_params(params: dict) -> str:
    chunks = []
    if params.get("hotspot_name"):
        chunks.append(str(params["hotspot_name"]))
    hotspot = params.get("hotspot")
    if isinstance(hotspot, dict):
        for key in (
            "name",
            "kernel_name",
            "op",
            "operator",
            "symbol",
            "module",
            "source",
            "trace_name",
        ):
            if hotspot.get(key):
                chunks.append(str(hotspot[key]))
        chunks.append(json.dumps(hotspot, ensure_ascii=False))
    if params.get("analysis_md_path"):
        try:
            content = Path(params["analysis_md_path"]).read_text(
                encoding="utf-8", errors="replace"
            )
            # Keep this bounded; analysis reports can be large.
            chunks.append(content[:20000])
        except OSError:
            pass
    return "\n".join(chunks)


def hotspot_terms(text: str) -> list[str]:
    raw_tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_.$:/<>-]{2,}", text or "")
    stop = {
        "the",
        "and",
        "for",
        "with",
        "from",
        "trace",
        "kernel",
        "operator",
        "duration",
        "self",
        "cuda",
        "hip",
        "vllm",
        "torch",
        "triton",
    }
    terms = []
    seen = set()
    for token in raw_tokens:
        token = token.strip("`'\" ")
        if token.lower() in stop or len(token) < 3:
            continue
        pieces = [token]
        pieces.extend(
            part for part in re.split(r"[^A-Za-z0-9_]+", token) if len(part) >= 3
        )
        pieces.extend(part for part in token.split("_") if len(part) >= 3)
        lowered_token = token.lower()
        for suffix in ("_kernel", "_fwd", "_bwd", "_forward", "_backward"):
            if lowered_token.endswith(suffix) and len(token) > len(suffix) + 2:
                pieces.append(token[: -len(suffix)])
        for piece in pieces:
            lowered = piece.lower()
            if lowered not in seen and lowered not in stop:
                seen.add(lowered)
                terms.append(piece)
    # Prefer operator-looking terms first.
    terms.sort(
        key=lambda item: (0 if any(ch in item for ch in "_.$:/<>") else 1, -len(item))
    )
    return terms[:80]


def load_or_build_operator_index(params: dict) -> tuple[dict | None, dict | None]:
    index_path = params.get("operator_index_path")
    if index_path:
        try:
            return json.loads(Path(index_path).read_text(encoding="utf-8")), None
        except (OSError, json.JSONDecodeError) as exc:
            return None, {"success": False, "error": str(exc)}
    if not params.get("container_name"):
        return None, None
    payload = json.loads(
        build_vllm_operator_index(
            {
                "container_name": params["container_name"],
                "vllm_repo_path": params.get("vllm_repo_path"),
                "container_workdir": params.get("container_workdir")
                or CONTAINER_HELPER_DIR,
                "force_rebuild": False,
                "include_source_context": False,
            }
        )
    )
    if not payload.get("success"):
        return None, payload
    try:
        return (
            json.loads(Path(payload["host_index_path"]).read_text(encoding="utf-8")),
            None,
        )
    except (OSError, json.JSONDecodeError) as exc:
        return None, {"success": False, "error": str(exc)}


def score_json_against_terms(value, terms: list[str]) -> int:
    text = json.dumps(value, ensure_ascii=False).lower()
    score = 0
    for term in terms:
        lowered = term.lower()
        if lowered in text:
            score += max(1, min(20, len(lowered)))
    return score


def ranked_index_matches(
    index: dict | None, terms: list[str], top_k: int
) -> tuple[list[dict], list[dict]]:
    if not index:
        return [], []
    operators = []
    for op in index.get("operators") or []:
        score = score_json_against_terms(op, terms)
        name = str(op.get("name") or "")
        if any(term.lower() == name.lower() for term in terms):
            score += 100
        if score:
            operators.append({"score": score, **op})
    kernels = []
    for kernel in index.get("kernels") or []:
        score = score_json_against_terms(kernel, terms)
        name = str(kernel.get("name") or "")
        qualified = str(kernel.get("qualified_name") or "")
        if any(term.lower() in {name.lower(), qualified.lower()} for term in terms):
            score += 80
        if score:
            kernels.append({"score": score, **kernel})
    operators.sort(key=lambda item: item["score"], reverse=True)
    kernels.sort(key=lambda item: item["score"], reverse=True)
    return operators[:top_k], kernels[:top_k]


def primary_hotspot_terms(params: dict) -> list[str]:
    chunks = []
    if params.get("hotspot_name"):
        chunks.append(str(params["hotspot_name"]))
    hotspot = params.get("hotspot")
    if isinstance(hotspot, dict):
        for key in ("name", "kernel_name", "op", "operator", "symbol", "trace_name"):
            if hotspot.get(key):
                chunks.append(str(hotspot[key]))
    terms = []
    seen = set()
    for chunk in chunks:
        for token in hotspot_terms(chunk):
            pieces = [token]
            pieces.extend(
                part for part in re.split(r"::|->|/|\\.|<|>|\\s+", token) if part
            )
            for piece in pieces:
                cleaned = piece.strip("`'\" ,:;()")
                if len(cleaned) < 3:
                    continue
                lowered = cleaned.lower()
                if lowered not in seen:
                    seen.add(lowered)
                    terms.append(cleaned)
    return terms


def primary_match_score(match: dict, primary_terms: list[str]) -> int:
    if not primary_terms:
        return 0
    name = str(match.get("name") or "").lower()
    qualified = str(match.get("qualified_name") or "").lower()
    definition = match.get("definition") or {}
    path = str(definition.get("path") or "").lower()
    score = 0
    for term in primary_terms:
        lowered = term.lower()
        if lowered == name or lowered == qualified:
            score = max(score, 300)
        elif lowered in {
            name.split("::")[-1],
            qualified.split(".")[-1],
            qualified.split("::")[-1],
        }:
            score = max(score, 260)
        elif lowered and (lowered in name or lowered in qualified):
            score = max(score, 220)
        elif lowered and lowered in path:
            score = max(score, 80)
    return score


def target_from_match(match: dict, kind: str, reason: str) -> dict:
    return {
        "kind": kind,
        "name": match.get("name"),
        "qualified_name": match.get("qualified_name"),
        "definition": match.get("definition"),
        "score": match.get("score"),
        "selection_reason": reason,
    }


def choose_recommended_target(
    operator_matches: list[dict], kernel_matches: list[dict], primary_terms: list[str]
) -> tuple[dict | None, str, list[dict]]:
    primary_kernel_matches = [
        {**match, "primary_match_score": primary_match_score(match, primary_terms)}
        for match in kernel_matches
    ]
    primary_kernel_matches = [
        match for match in primary_kernel_matches if match["primary_match_score"]
    ]
    primary_kernel_matches.sort(
        key=lambda item: (item["primary_match_score"], item.get("score", 0)),
        reverse=True,
    )
    if primary_kernel_matches:
        best = primary_kernel_matches[0]
        nearby = [{"kind": "vllm_custom_op", **match} for match in operator_matches] + [
            {"kind": match.get("kind") or "kernel_or_implementation", **match}
            for match in kernel_matches
            if match is not best
        ]
        return (
            target_from_match(
                best,
                best.get("kind") or "vllm_wrapper_or_kernel",
                "primary_hotspot_name_matched_kernel_or_wrapper",
            ),
            "high" if best["primary_match_score"] >= 220 else "medium",
            nearby[:12],
        )

    primary_operator_matches = [
        {**match, "primary_match_score": primary_match_score(match, primary_terms)}
        for match in operator_matches
    ]
    primary_operator_matches = [
        match for match in primary_operator_matches if match["primary_match_score"]
    ]
    primary_operator_matches.sort(
        key=lambda item: (item["primary_match_score"], item.get("score", 0)),
        reverse=True,
    )
    if primary_operator_matches:
        best = primary_operator_matches[0]
        nearby = [
            {"kind": match.get("kind") or "kernel_or_implementation", **match}
            for match in kernel_matches
        ] + [
            {"kind": "vllm_custom_op", **match}
            for match in operator_matches
            if match is not best
        ]
        return (
            target_from_match(
                best, "vllm_custom_op", "primary_hotspot_name_matched_custom_op"
            ),
            "high" if best["primary_match_score"] >= 220 else "medium",
            nearby[:12],
        )

    if operator_matches:
        best = operator_matches[0]
        nearby = [
            {"kind": match.get("kind") or "kernel_or_implementation", **match}
            for match in kernel_matches
        ] + [{"kind": "vllm_custom_op", **match} for match in operator_matches[1:]]
        return (
            target_from_match(best, "vllm_custom_op", "best_context_operator_match"),
            "high" if best.get("score", 0) >= 80 else "medium",
            nearby[:12],
        )
    if kernel_matches:
        best = kernel_matches[0]
        return (
            target_from_match(
                best,
                best.get("kind") or "kernel_or_implementation",
                "best_context_kernel_match",
            ),
            "medium" if best.get("score", 0) >= 80 else "low",
            [
                {"kind": match.get("kind") or "kernel_or_implementation", **match}
                for match in kernel_matches[1:13]
            ],
        )
    return None, "low", []


def resolver_markdown(report: dict) -> str:
    lines = [
        f"# TraceLens Hotspot Resolution: `{report.get('hotspot_name')}`",
        "",
        f"- Confidence: `{report.get('confidence')}`",
        f"- Recommended target: `{json.dumps(report.get('recommended_target'), ensure_ascii=False)}`",
        f"- Primary query terms: `{', '.join(report.get('primary_query_terms') or [])}`",
        "",
        "## Query Terms",
        "",
        ", ".join(f"`{term}`" for term in report.get("query_terms", [])[:30])
        or "No query terms.",
        "",
        "## Operator Matches",
    ]
    for match in report.get("operator_matches", [])[:8]:
        definition = match.get("definition") or {}
        lines.extend(
            [
                "",
                f"### `{match.get('name')}` score={match.get('score')}",
                f"- Definition: `{definition.get('path')}:{definition.get('line')}`",
                f"- Qualified name: `{match.get('qualified_name')}`",
            ]
        )
    lines.extend(["", "## Kernel / Implementation Matches"])
    for match in report.get("kernel_matches", [])[:8]:
        definition = match.get("definition") or {}
        lines.extend(
            [
                "",
                f"### `{match.get('name')}` score={match.get('score')}",
                f"- Kind: `{match.get('kind')}`",
                f"- Definition: `{definition.get('path')}:{definition.get('line')}`",
            ]
        )
    nearby = report.get("nearby_candidates") or []
    if nearby:
        lines.extend(["", "## Nearby Candidates", ""])
        for match in nearby[:8]:
            definition = match.get("definition") or {}
            lines.extend(
                [
                    f"- `{match.get('name')}` ({match.get('kind')}) score={match.get('score')}",
                    f"  - `{definition.get('path')}:{definition.get('line')}`",
                ]
            )
    lines.extend(["", "## Next Actions"])
    for action in report.get("next_actions", []):
        lines.append(f"- {action}")
    return "\n".join(lines) + "\n"


def resolve_tracelens_hotspot_to_vllm_op(params, **kwargs):
    del kwargs
    text = hotspot_text_from_params(params)
    terms = hotspot_terms(text)
    if not terms:
        return json.dumps(
            {
                "success": False,
                "error": "Provide hotspot_name, hotspot, or analysis_md_path with resolvable text.",
            }
        )
    top_k = int(params.get("top_k") or 8)
    index, error = load_or_build_operator_index(params)
    if error:
        return json.dumps(error, ensure_ascii=False)
    operator_matches, kernel_matches = ranked_index_matches(index, terms, top_k)
    primary_terms = primary_hotspot_terms(params)

    fallback_report = None
    if params.get("container_name") and (not operator_matches or not kernel_matches):
        try:
            fallback_name = params.get("hotspot_name") or terms[0]
            fallback = json.loads(
                analyze_vllm_kernel_implementation(
                    {
                        "container_name": params["container_name"],
                        "kernel_name": fallback_name,
                        "vllm_repo_path": params.get("vllm_repo_path"),
                        "container_workdir": params.get("container_workdir")
                        or CONTAINER_HELPER_DIR,
                        "output_root": params.get("output_root"),
                    }
                )
            )
            if fallback.get("success"):
                fallback_report = fallback
        except Exception as exc:
            fallback_report = {"success": False, "error": str(exc)}

    recommended, confidence, nearby_candidates = choose_recommended_target(
        operator_matches, kernel_matches, primary_terms
    )

    report = {
        "schema_version": 1,
        "hotspot_name": params.get("hotspot_name"),
        "hotspot": params.get("hotspot"),
        "query_terms": terms,
        "primary_query_terms": primary_terms,
        "confidence": confidence,
        "recommended_target": recommended,
        "operator_matches": operator_matches,
        "kernel_matches": kernel_matches,
        "nearby_candidates": nearby_candidates,
        "fallback_source_search": fallback_report,
        "source": {
            "operator_index_path": params.get("operator_index_path"),
            "analysis_md_path": params.get("analysis_md_path"),
            "container_name": params.get("container_name"),
            "vllm_repo_path": params.get("vllm_repo_path"),
        },
        "next_actions": [
            "Capture signature/fixture in eager mode; sample_count must be greater than zero before creating replay workspace.",
            "Create a replay workspace with kernelLab.create_vllm_op_replay_workspace once a real fixture or call target is available.",
            "Treat baseline_op.py as the original-callable oracle. The optimized code belongs in candidates/candidate.py.",
            "Run baseline/replay correctness and benchmark before writing or promoting a candidate.",
            "Use rocProf PMC/PC sampling/ATT only after a candidate has correctness and benchmark evidence.",
        ],
    }
    output_root = Path(
        params.get("output_root") or (vaoforce_home() / "codeScope_reports")
    )
    output_root.mkdir(parents=True, exist_ok=True)
    report_path = (
        output_root
        / f"hotspot_resolution_{slugify(terms[0])}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    )
    write(report_path, json.dumps(report, ensure_ascii=False, indent=2))
    write(report_path.with_suffix(".md"), resolver_markdown(report))
    return json.dumps(
        {
            "success": True,
            "resolution_report": report,
            "resolution_report_path": str(report_path),
            "resolution_report_md": str(report_path.with_suffix(".md")),
            "recommended_target": recommended,
            "confidence": confidence,
            "operator_matches": operator_matches[: min(5, top_k)],
            "kernel_matches": kernel_matches[: min(5, top_k)],
            "next_actions": report["next_actions"],
        },
        ensure_ascii=False,
    )


def create_kernel_lab_workspace(params, **kwargs):
    del kwargs
    if params.get("op_report_path"):
        try:
            report = json.loads(
                Path(params["op_report_path"]).read_text(encoding="utf-8")
            )
        except OSError as exc:
            return json.dumps({"success": False, "error": str(exc)})
    else:
        report = params.get("op_report")
    if not isinstance(report, dict):
        return json.dumps(
            {"success": False, "error": "Provide op_report_path or op_report."}
        )
    return json.dumps(create_workspace_from_report(report, params), ensure_ascii=False)


def capture_vllm_op_signature(params, **kwargs):
    del kwargs
    for required in ("container_name", "model", "target_op"):
        if not params.get(required):
            return json.dumps(
                {"success": False, "error": f"Missing required parameter: {required}"}
            )
    workflow_id = f"op-signature-{uuid_like()}"
    status_file = workflow_root() / f"{workflow_id}.status.json"
    status = {
        "success": True,
        "workflow_id": workflow_id,
        "stage": "submitted",
        "container_name": params["container_name"],
        "model": params["model"],
        "target_op": params["target_op"],
        "updated_at": time.time(),
    }
    write_status(status_file, status)
    process = multiprocessing.Process(
        target=run_signature_capture_workflow,
        args=(str(status_file), params),
        daemon=False,
    )
    process.start()
    status.update(
        {"workflow_pid": process.pid, "stage": "running", "updated_at": time.time()}
    )
    write_status(status_file, status)
    return json.dumps(
        {
            "success": True,
            "workflow_id": workflow_id,
            "workflow_pid": process.pid,
            "status_file": str(status_file),
            "container_name": params["container_name"],
            "target_op": params["target_op"],
        }
    )


def capture_vllm_op_replay_fixture(params, **kwargs):
    del kwargs
    for required in ("container_name", "model", "target_op"):
        if not params.get(required):
            return json.dumps(
                {"success": False, "error": f"Missing required parameter: {required}"}
            )
    workflow_id = f"op-fixture-{uuid_like()}"
    status_file = workflow_root() / f"{workflow_id}.status.json"
    status = {
        "success": True,
        "workflow_id": workflow_id,
        "stage": "submitted",
        "container_name": params["container_name"],
        "model": params["model"],
        "target_op": params["target_op"],
        "updated_at": time.time(),
    }
    write_status(status_file, status)
    process = multiprocessing.Process(
        target=run_replay_fixture_capture_workflow,
        args=(str(status_file), params),
        daemon=False,
    )
    process.start()
    status.update(
        {"workflow_pid": process.pid, "stage": "running", "updated_at": time.time()}
    )
    write_status(status_file, status)
    return json.dumps(
        {
            "success": True,
            "workflow_id": workflow_id,
            "workflow_pid": process.pid,
            "status_file": str(status_file),
            "container_name": params["container_name"],
            "target_op": params["target_op"],
        }
    )


def poll_vllm_op_signature_capture(params, **kwargs):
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
    workflow_pid = status.get("workflow_pid")
    if workflow_pid and status.get("stage") not in {
        "completed",
        "failed",
        "serve_ready_timeout",
    }:
        try:
            os.kill(int(workflow_pid), 0)
            running = True
        except ProcessLookupError:
            running = False
        except PermissionError:
            running = True
        status["running"] = running
    if status.get("signature_path") and not status.get("samples"):
        content = read_container_file(
            status["container_name"], status["signature_path"]
        )
        if content:
            status["samples"] = [
                json.loads(line) for line in content.splitlines() if line.strip()
            ]
            status["sample_count"] = len(status["samples"])
    if status.get("signature_meta_path") and not status.get("signature_meta"):
        content = read_container_file(
            status["container_name"], status["signature_meta_path"]
        )
        if content.strip():
            status["signature_meta"] = json.loads(content)
            if not status.get("sample_count"):
                status["fallback_candidates"] = build_capture_fallback_candidates(
                    status, status["signature_meta"]
                )
    write_status(status_file, status)
    return json.dumps({"success": True, "workflow_status": status}, ensure_ascii=False)


def poll_vllm_op_replay_fixture_capture(params, **kwargs):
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
    workflow_pid = status.get("workflow_pid")
    if workflow_pid and status.get("stage") not in {
        "completed",
        "failed",
        "serve_ready_timeout",
    }:
        try:
            os.kill(int(workflow_pid), 0)
            running = True
        except ProcessLookupError:
            running = False
        except PermissionError:
            running = True
        status["running"] = running
    if status.get("summary_path") and not status.get("fixture_summary"):
        content = read_container_file(status["container_name"], status["summary_path"])
        if content.strip():
            status["fixture_summary"] = json.loads(content)
            status["fixture_captured"] = True
    write_status(status_file, status)
    return json.dumps({"success": True, "workflow_status": status}, ensure_ascii=False)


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


def uuid_like() -> str:
    return f"{int(time.time())}-{os.getpid()}-{int(time.time() * 1000000) % 1000000}"
