#!/usr/bin/env python3
"""Summarize PyTorch profiler traces into compact JSON evidence.

This script is intentionally dependency-free so VAOForce agents can run it
against large `.pt.trace.json` or `.pt.trace.json.gz` files before reading any
trace content into the model context.
"""

from __future__ import annotations

import argparse
import bisect
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re
from typing import Any

DEFAULT_FOCUS_RE = (
    r"moe|fused_moe|FusedMoE|attention|paged|rms|norm|gemm|matmul|"
    r"sampling|all_reduce|all_gather|reduce_scatter|all_to_all|triton"
)


def load_trace(path: Path) -> dict[str, Any]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def interval(event: dict[str, Any]) -> tuple[float, float]:
    start = as_float(event.get("ts"))
    duration = as_float(event.get("dur"))
    return start, start + max(duration, 0.0)


def event_name(event: dict[str, Any]) -> str:
    args = event.get("args") or {}
    kernel = args.get("kernel")
    if kernel:
        return str(kernel)
    return str(event.get("name") or "")


def is_duration_event(event: dict[str, Any]) -> bool:
    return (
        event.get("ph") == "X"
        and event.get("ts") is not None
        and event.get("dur") is not None
    )


def is_gpu_kernel_event(event: dict[str, Any]) -> bool:
    args = event.get("args") or {}
    cat = str(event.get("cat") or "").lower()
    name = str(event.get("name") or "").lower()
    return bool(args.get("kernel")) or "kernel" in name or "gpu" in cat


def is_cpu_or_scope_event(event: dict[str, Any]) -> bool:
    if not is_duration_event(event) or is_gpu_kernel_event(event):
        return False
    cat = str(event.get("cat") or "").lower()
    return cat in {"cpu_op", "user_annotation", "python_function"} or bool(
        (event.get("args") or {}).get("Input Dims")
    )


def input_signature(event: dict[str, Any]) -> dict[str, Any] | None:
    args = event.get("args") or {}
    dims = args.get("Input Dims")
    types = args.get("Input type")
    strides = args.get("Input Strides")
    concrete = args.get("Concrete Inputs")
    if dims is None and types is None and strides is None:
        return None
    return {
        "input_dims": dims,
        "input_types": types,
        "input_strides": strides,
        "concrete_inputs": concrete,
    }


def signature_key(signature: dict[str, Any] | None) -> str:
    if signature is None:
        return ""
    return json.dumps(signature, sort_keys=True, separators=(",", ":"))


def compact_event(
    event: dict[str, Any], include_signature: bool = True
) -> dict[str, Any]:
    args = event.get("args") or {}
    start, end = interval(event)
    payload: dict[str, Any] = {
        "name": event_name(event),
        "trace_name": event.get("name"),
        "cat": event.get("cat"),
        "dur_us": round(as_float(event.get("dur")), 3),
        "ts_us": round(start, 3),
        "end_us": round(end, 3),
        "pid": event.get("pid"),
        "tid": event.get("tid"),
    }
    if args.get("External id") is not None:
        payload["external_id"] = args.get("External id")
    if args.get("kernel"):
        payload["kernel"] = args.get("kernel")
    if args.get("grid"):
        payload["grid"] = args.get("grid")
    if args.get("block"):
        payload["block"] = args.get("block")
    if include_signature:
        signature = input_signature(event)
        if signature:
            payload["signature"] = signature
    return payload


def aggregate_events(events: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    aggregates: dict[str, dict[str, Any]] = {}
    for event in events:
        name = event_name(event)
        if not name:
            continue
        entry = aggregates.setdefault(
            name,
            {
                "name": name,
                "count": 0,
                "total_dur_us": 0.0,
                "max_dur_us": 0.0,
                "example": None,
                "signatures": {},
            },
        )
        dur = as_float(event.get("dur"))
        entry["count"] += 1
        entry["total_dur_us"] += dur
        entry["max_dur_us"] = max(entry["max_dur_us"], dur)
        if entry["example"] is None or dur > entry["example"].get("dur_us", 0):
            entry["example"] = compact_event(event)
        sig = input_signature(event)
        key = signature_key(sig)
        if key:
            sig_entry = entry["signatures"].setdefault(
                key, {"count": 0, "signature": sig}
            )
            sig_entry["count"] += 1

    result = []
    for entry in aggregates.values():
        signatures = sorted(
            entry.pop("signatures").values(),
            key=lambda item: item["count"],
            reverse=True,
        )
        entry["total_dur_us"] = round(entry["total_dur_us"], 3)
        entry["max_dur_us"] = round(entry["max_dur_us"], 3)
        entry["signatures"] = signatures[:3]
        result.append(entry)
    result.sort(key=lambda item: item["total_dur_us"], reverse=True)
    return result[:limit]


class IntervalIndex:
    def __init__(self, events: list[dict[str, Any]]) -> None:
        self.by_key: dict[
            tuple[Any, Any], list[tuple[float, float, dict[str, Any]]]
        ] = defaultdict(list)
        self.by_pid: dict[Any, list[tuple[float, float, dict[str, Any]]]] = defaultdict(
            list
        )
        self.by_external_id: dict[Any, dict[str, Any]] = {}
        for event in events:
            start, end = interval(event)
            row = (start, end, event)
            self.by_key[(event.get("pid"), event.get("tid"))].append(row)
            self.by_pid[event.get("pid")].append(row)
            external_id = (event.get("args") or {}).get("External id")
            if external_id is not None:
                existing = self.by_external_id.get(external_id)
                # Prefer semantic/scoped events with recorded inputs; otherwise use
                # the longest event for the same external id.
                if existing is None:
                    self.by_external_id[external_id] = event
                elif input_signature(event) and not input_signature(existing):
                    self.by_external_id[external_id] = event
                elif input_signature(event) == input_signature(existing) and as_float(
                    event.get("dur")
                ) > as_float(existing.get("dur")):
                    self.by_external_id[external_id] = event
        self.starts_by_key: dict[tuple[Any, Any], list[float]] = {}
        self.starts_by_pid: dict[Any, list[float]] = {}
        for key, rows in self.by_key.items():
            rows.sort(key=lambda row: row[0])
            self.starts_by_key[key] = [row[0] for row in rows]
        for pid, rows in self.by_pid.items():
            rows.sort(key=lambda row: row[0])
            self.starts_by_pid[pid] = [row[0] for row in rows]

    @staticmethod
    def _find(
        rows: list[tuple[float, float, dict[str, Any]]],
        starts: list[float],
        start: float,
        end: float,
    ) -> dict[str, Any] | None:
        pos = bisect.bisect_right(starts, start)
        best: tuple[float, dict[str, Any]] | None = None
        # Recent enclosing scopes are usually close to the kernel launch event.
        for i in range(pos - 1, max(-1, pos - 1500), -1):
            row_start, row_end, event = rows[i]
            if row_start <= start and row_end >= end:
                dur = row_end - row_start
                if best is None or dur < best[0]:
                    best = (dur, event)
            if row_start < start - 5_000_000:
                break
        return best[1] if best else None

    def find_owner(self, event: dict[str, Any]) -> dict[str, Any] | None:
        external_id = (event.get("args") or {}).get("External id")
        if external_id is not None and external_id in self.by_external_id:
            return self.by_external_id[external_id]
        start, end = interval(event)
        key = (event.get("pid"), event.get("tid"))
        rows = self.by_key.get(key)
        starts = self.starts_by_key.get(key)
        if rows and starts:
            found = self._find(rows, starts, start, end)
            if found:
                return found
        rows = self.by_pid.get(event.get("pid"))
        starts = self.starts_by_pid.get(event.get("pid"))
        if rows and starts:
            return self._find(rows, starts, start, end)
        return None


def kernel_owner_mappings(
    kernel_events: list[dict[str, Any]],
    scope_events: list[dict[str, Any]],
    focus_re: re.Pattern[str],
    limit: int,
) -> list[dict[str, Any]]:
    index = IntervalIndex(scope_events)
    mappings = []
    selected = representative_kernel_events(
        [event for event in kernel_events if focus_re.search(event_name(event))]
    )
    if not selected:
        selected = representative_kernel_events(kernel_events)
    for event in selected[:limit]:
        external_id = (event.get("args") or {}).get("External id")
        owner = index.find_owner(event)
        via_external_id = bool(
            owner is not None
            and external_id is not None
            and (owner.get("args") or {}).get("External id") == external_id
        )
        mappings.append(
            {
                "kernel": compact_event(event, include_signature=False),
                "owner": compact_event(owner) if owner else None,
                "confidence": (
                    "external-id"
                    if via_external_id
                    else "time-window" if owner else "unresolved"
                ),
                "reason": (
                    "kernel event shares External id with this CPU/operator event"
                    if via_external_id
                    else (
                        "kernel event is enclosed by this CPU/user annotation interval"
                        if owner
                        else "no enclosing CPU/user annotation interval found"
                    )
                ),
            }
        )
    return mappings


def representative_kernel_events(
    kernel_events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return one high-duration representative event per kernel name.

    Ordering by aggregate kernel cost gives better agent evidence than taking the
    first N launches from the trace, because repeated short kernels can otherwise
    hide the important focused kernel.
    """
    grouped: dict[str, dict[str, Any]] = {}
    for event in kernel_events:
        name = event_name(event)
        if not name:
            continue
        entry = grouped.setdefault(name, {"total": 0.0, "event": event})
        dur = as_float(event.get("dur"))
        entry["total"] += dur
        if dur > as_float(entry["event"].get("dur")):
            entry["event"] = event
    return [
        item["event"]
        for item in sorted(
            grouped.values(), key=lambda entry: entry["total"], reverse=True
        )
    ]


def summarize_trace(
    path: Path, focus_regex: str, top_n: int, mapping_limit: int
) -> dict[str, Any]:
    trace = load_trace(path)
    events = [
        event
        for event in trace.get("traceEvents", [])
        if isinstance(event, dict) and is_duration_event(event)
    ]
    focus_re = re.compile(focus_regex, re.IGNORECASE)

    cpu_events = [event for event in events if is_cpu_or_scope_event(event)]
    kernel_events = [event for event in events if is_gpu_kernel_event(event)]
    focused_events = [
        event
        for event in events
        if focus_re.search(event_name(event))
        or focus_re.search(str(event.get("name") or ""))
    ]

    operator_events = [
        event
        for event in cpu_events
        if input_signature(event)
        or str(event.get("cat") or "").lower() == "user_annotation"
    ]
    focus_operator_events = [
        event
        for event in operator_events
        if focus_re.search(event_name(event))
        or focus_re.search(str(event.get("name") or ""))
    ]
    focus_kernel_events = [
        event for event in kernel_events if focus_re.search(event_name(event))
    ]

    return {
        "source": str(path),
        "kind": "torch_trace",
        "trace_name": trace.get("traceName"),
        "trace_id": trace.get("trace_id"),
        "record_shapes": trace.get("record_shapes"),
        "profile_memory": trace.get("profile_memory"),
        "event_counts": {
            "duration_events": len(events),
            "cpu_or_scope_events": len(cpu_events),
            "kernel_events": len(kernel_events),
            "focused_events": len(focused_events),
        },
        "focus_regex": focus_regex,
        "top_operators": aggregate_events(operator_events, top_n),
        "top_kernels": aggregate_events(kernel_events, top_n),
        "focused_operators": aggregate_events(focus_operator_events, top_n),
        "focused_kernels": aggregate_events(focus_kernel_events, top_n),
        "kernel_to_operator_candidates": kernel_owner_mappings(
            kernel_events, cpu_events, focus_re, mapping_limit
        ),
        "next_questions": [
            "Does one semantic operator dominate the model trace?",
            "Do focused kernels dominate their owning operator, or is time spread across routing/layout/communication?",
            "Are operator input shapes stable enough for replay or should more workload traces be summarized?",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "trace_path", type=Path, help="Path to .pt.trace.json or .pt.trace.json.gz"
    )
    parser.add_argument(
        "--focus-regex",
        default=DEFAULT_FOCUS_RE,
        help="Regex used for focused operator/kernel sections",
    )
    parser.add_argument(
        "--top", type=int, default=20, help="Number of top operators/kernels to include"
    )
    parser.add_argument(
        "--mapping-limit",
        type=int,
        default=20,
        help="Number of kernel->operator mappings to include",
    )
    parser.add_argument("--output", type=Path, help="Optional JSON output path")
    args = parser.parse_args()

    summary = summarize_trace(
        args.trace_path, args.focus_regex, args.top, args.mapping_limit
    )
    encoded = json.dumps(summary, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
