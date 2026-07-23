from __future__ import annotations

import json
import os
import re
import secrets
import uuid
from datetime import datetime, timezone
from pathlib import Path


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def vaoforce_home() -> Path:
    return Path(os.getenv("VAOFORCE_HOME", Path.home() / ".vaoforce")).expanduser()


def projects_root() -> Path:
    return vaoforce_home() / "projects"


def index_path() -> Path:
    return projects_root() / "project_index.json"


def plugin_root() -> Path:
    return Path(__file__).resolve().parent


def plugin_data_dir() -> Path:
    return plugin_root() / "data"


def legacy_experience_path() -> Path:
    return projects_root() / "project_manager_experience.json"


def experience_path() -> Path:
    path = plugin_data_dir() / "project_manager_experience.json"
    old_path = legacy_experience_path()
    if old_path.exists() and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(old_path.read_text(encoding="utf-8"), encoding="utf-8")
    return path


def avoid_records_path() -> Path:
    return plugin_data_dir() / "avoid_records.json"


def level_for_xp(xp: int) -> dict:
    levels = [
        (0, "L1 Apprentice PM"),
        (50, "L2 Project Coordinator"),
        (150, "L3 Optimization PM"),
        (350, "L4 Senior Optimization PM"),
        (700, "L5 Principal Project Strategist"),
    ]
    current = levels[0]
    for threshold, name in levels:
        if xp >= threshold:
            current = (threshold, name)
    next_threshold = next(
        (threshold for threshold, _ in levels if threshold > xp), None
    )
    return {
        "level": current[1],
        "xp": xp,
        "next_level_xp": next_threshold,
    }


def load_experience_db() -> dict:
    db = read_json(
        experience_path(),
        {
            "version": 1,
            "manager": level_for_xp(0),
            "xp": 0,
            "experiences": [],
            "avoid_records": [],
            "usage_history": [],
            "created_at": utc_now(),
            "updated_at": utc_now(),
        },
    )
    db["manager"] = level_for_xp(int(db.get("xp") or 0))
    return db


def save_experience_db(db: dict) -> None:
    db["xp"] = max(0, int(db.get("xp") or 0))
    db["manager"] = level_for_xp(db["xp"])
    db["updated_at"] = utc_now()
    atomic_write_json(experience_path(), db)


def trigger_keywords_from_text(*values: str) -> list[str]:
    text = " ".join(value or "" for value in values).lower()
    raw = re.findall(r"[a-z0-9_./+-]{3,}|[\u4e00-\u9fff]{2,}", text)
    stop = {
        "the",
        "and",
        "for",
        "with",
        "this",
        "that",
        "project",
        "message",
        "context",
        "用户",
        "项目",
        "经理",
    }
    out = []
    for token in raw:
        token = token.strip("._-/")
        if token and token not in stop and token not in out:
            out.append(token)
    return out[:24]


def trigger_tools_from_text(*values: str) -> list[str]:
    text = " ".join(value or "" for value in values).lower()
    known = [
        "vllm_torch_profiling",
        "poll_torch_profiling_job",
        "bench_serve_vllm",
        "build_vllm_operator_index",
        "analyze_vllm_custom_op",
        "analyze_vllm_kernel_implementation",
        "capture_vllm_op_signature",
        "tracelens",
        "docker",
        "kernel",
        "benchmark",
        "profiling",
    ]
    return [item for item in known if item in text]


def enrich_experience_triggers(item: dict) -> dict:
    text_values = [
        item.get("summary", ""),
        item.get("message_to_project_manager", ""),
        item.get("user_note", ""),
        item.get("context", ""),
        item.get("project_goal", ""),
    ]
    item.setdefault("trigger_keywords", trigger_keywords_from_text(*text_values))
    item.setdefault("trigger_tools", trigger_tools_from_text(*text_values))
    item.setdefault(
        "trigger_context", item.get("context") or item.get("project_goal") or ""
    )
    item.setdefault("applies_to", ["project", "tool", "report"])
    item.setdefault("confidence", 0.5)
    item.setdefault("verified_count", 0)
    item.setdefault("rejected_count", 0)
    return item


def scene_snapshot(query: str = "", tool_name: str = "", context: str = "") -> dict:
    return {
        "query": query or "",
        "tool_name": tool_name or "",
        "context": context or "",
        "keywords": trigger_keywords_from_text(query, tool_name, context),
        "tools": trigger_tools_from_text(query, tool_name, context),
    }


def experience_scene(exp: dict) -> dict:
    trigger_context = (
        exp.get("trigger_context")
        or exp.get("context")
        or exp.get("project_goal")
        or ""
    )
    return {
        "experience_id": exp.get("id"),
        "title": exp.get("title"),
        "summary": exp.get("summary")
        or exp.get("message_to_project_manager")
        or exp.get("lesson")
        or "",
        "trigger_context": trigger_context,
        "keywords": list(exp.get("trigger_keywords") or []),
        "tools": list(exp.get("trigger_tools") or []),
    }


def scene_diff(current_scene: dict, exp: dict) -> dict:
    exp_scene = experience_scene(exp)
    current_keywords = set(current_scene.get("keywords") or [])
    exp_keywords = set(exp_scene.get("keywords") or [])
    current_tools = set(current_scene.get("tools") or [])
    exp_tools = set(exp_scene.get("tools") or [])
    return {
        "current_scene": current_scene,
        "experience_scene": exp_scene,
        "shared_keywords": sorted(current_keywords & exp_keywords),
        "current_only_keywords": sorted(current_keywords - exp_keywords),
        "experience_only_keywords": sorted(exp_keywords - current_keywords),
        "shared_tools": sorted(current_tools & exp_tools),
        "current_only_tools": sorted(current_tools - exp_tools),
        "experience_only_tools": sorted(exp_tools - current_tools),
    }


def rejected_context_penalty(
    enriched: dict, query_keywords: set[str], tool_name: str
) -> int:
    penalty = 0
    lowered_tool = (tool_name or "").lower()
    for rejected in enriched.get("rejected_contexts") or []:
        current_scene = rejected.get("scene_diff", {}).get("current_scene") or {}
        rejected_keywords = set(current_scene.get("keywords") or [])
        overlap = len(query_keywords & rejected_keywords)
        rejected_tool = str(current_scene.get("tool_name") or "").lower()
        if overlap >= 2:
            penalty += overlap * 4
        if lowered_tool and rejected_tool and lowered_tool == rejected_tool:
            penalty += 8
    return penalty


def recall_project_experience(params, **kwargs):
    del kwargs
    query = params.get("query") or ""
    tool_name = params.get("tool_name") or ""
    context = params.get("context") or ""
    limit = int(params.get("limit") or 5)
    query_keywords = set(trigger_keywords_from_text(query, tool_name, context))
    db = load_experience_db()
    candidates = []
    sources = []
    sources.extend(db.get("experiences") or [])
    sources.extend(db.get("user_project_feedback") or [])
    for item in sources:
        enriched = enrich_experience_triggers(dict(item))
        score = 0
        item_keywords = set(enriched.get("trigger_keywords") or [])
        item_tools = set(enriched.get("trigger_tools") or [])
        score += len(query_keywords & item_keywords) * 3
        if tool_name and tool_name in item_tools:
            score += 8
        if (
            tool_name
            and tool_name.lower() in json.dumps(enriched, ensure_ascii=False).lower()
        ):
            score += 4
        score += int(enriched.get("verified_count") or 0) * 2
        score -= int(enriched.get("rejected_count") or 0) * 3
        score -= rejected_context_penalty(enriched, query_keywords, tool_name)
        if score > 0:
            enriched["recall_score"] = score
            candidates.append(enriched)
    candidates.sort(key=lambda item: item.get("recall_score", 0), reverse=True)
    avoid_records = db.get("avoid_records") or []
    return json.dumps(
        {
            "success": True,
            "query": query,
            "tool_name": tool_name,
            "matches": candidates[:limit],
            "avoid_records": avoid_records[: min(5, len(avoid_records))],
            "manager": db.get("manager"),
        },
        ensure_ascii=False,
    )


def archive_project_manager_message(project: dict, closure: dict) -> None:
    message = (closure.get("message_to_project_manager") or "").strip()
    user_note = (closure.get("user_note") or "").strip()
    if not message and not user_note:
        return
    db = load_experience_db()
    db.setdefault("user_project_feedback", []).append(
        enrich_experience_triggers(
            {
                "id": f"pm-note-{uuid.uuid4().hex[:10]}",
                "project_code": project.get("code"),
                "project_uuid": project.get("uuid"),
                "project_goal": project.get("goal"),
                "goal_achieved": closure.get("goal_achieved"),
                "user_note": user_note,
                "message_to_project_manager": message,
                "verify_later": True,
                "created_at": utc_now(),
            }
        )
    )
    save_experience_db(db)


def talk_to_project_manager(params, **kwargs):
    del kwargs
    message = (params.get("message") or "").strip()
    if not message:
        return json.dumps(
            {"success": False, "error": "message is required"}, ensure_ascii=False
        )
    project = None
    project_code = params.get("project_code")
    try:
        if project_code:
            project = load_project_by_uuid(resolve_uuid(code=project_code))
        else:
            index = load_index()
            if index.get("active_uuid"):
                project = load_project_by_uuid(index["active_uuid"])
    except Exception:
        project = None

    db = load_experience_db()
    item = enrich_experience_triggers(
        {
            "id": f"pm-note-{uuid.uuid4().hex[:10]}",
            "project_code": (project or {}).get("code") or project_code,
            "project_uuid": (project or {}).get("uuid"),
            "project_goal": (project or {}).get("goal"),
            "message_to_project_manager": message,
            "context": params.get("context") or "",
            "verify_later": True,
            "created_at": utc_now(),
        }
    )
    db.setdefault("user_project_feedback", []).append(item)
    save_experience_db(db)
    return json.dumps(
        {
            "success": True,
            "message": "Message archived for ProjectMgr validation.",
            "feedback": item,
            "experience_db_path": str(experience_path()),
        },
        ensure_ascii=False,
    )


def speak_to_project_manager(params, **kwargs):
    return talk_to_project_manager(params, **kwargs)


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def audit_log_path(project: dict) -> Path:
    return Path(project["workspace"]) / "project_audit.jsonl"


def retrospective_input_path(project: dict) -> Path:
    return Path(project["workspace"]) / "project_retrospective_input.json"


def compact_audit_value(value, limit: int = 6000):
    if value is None or isinstance(value, (int, float, bool)):
        return value
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit] + "…"
    try:
        text = json.dumps(value, ensure_ascii=False, default=str)
    except TypeError:
        text = str(value)
    return text if len(text) <= limit else text[:limit] + "…"


def normalize_audit_event(event: dict) -> dict:
    now = utc_now()
    payload = {
        "event_id": event.get("event_id") or f"audit-{uuid.uuid4().hex[:12]}",
        "event_type": event.get("event_type") or "event",
        "recorded_at": event.get("recorded_at") or now,
    }
    for key, value in event.items():
        if key in payload:
            continue
        payload[key] = compact_audit_value(value)
    return payload


def append_project_audit_event(project_or_code, event: dict) -> dict | None:
    try:
        if isinstance(project_or_code, dict):
            project = project_or_code
        else:
            project = load_project_by_uuid(resolve_uuid(code=project_or_code))
        payload = normalize_audit_event(
            {
                "project_code": project.get("code"),
                "project_uuid": project.get("uuid"),
                **(event or {}),
            }
        )
        path = audit_log_path(project)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        project["audit_log_path"] = str(path)
        return payload
    except Exception:
        return None


def append_active_project_audit_event(event: dict) -> dict | None:
    try:
        index = load_index()
        active_uuid = index.get("active_uuid")
        if not active_uuid:
            return None
        project = load_project_by_uuid(active_uuid)
        return append_project_audit_event(project, event)
    except Exception:
        return None


def read_project_audit_events(project: dict, limit: int | None = None) -> list[dict]:
    path = audit_log_path(project)
    if not path.exists():
        return []
    events = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return events[-limit:] if limit else events


def audit_event_text(event: dict) -> str:
    for key in ("summary", "content", "message", "error", "details"):
        value = event.get(key)
        if not value:
            continue
        if isinstance(value, str):
            return value
        return compact_audit_value(value, limit=600)
    return ""


def is_user_correction(event: dict) -> bool:
    text = audit_event_text(event).lower()
    markers = [
        "不是",
        "不对",
        "错",
        "失败",
        "为什么",
        "太",
        "应该",
        "不要",
        "not",
        "wrong",
        "failed",
        "should",
        "why",
    ]
    return event.get("event_type") in {"user_message", "user_feedback"} and any(
        marker in text for marker in markers
    )


def collect_project_artifacts(project: dict) -> list[dict]:
    artifacts = []
    for step in project.get("steps") or []:
        for artifact in step.get("artifacts") or []:
            artifacts.append(
                {
                    "step_id": step.get("step_id"),
                    "step_title": step.get("title"),
                    **artifact,
                }
            )
    for key in ("report_path", "audit_log_path", "retrospective_input_path"):
        if project.get(key):
            artifacts.append({"kind": key, "path": project[key]})
    return artifacts


def build_retrospective_lessons(project: dict, audit_events: list[dict]) -> list[dict]:
    lessons = []
    seen = set()
    for step in project.get("steps") or []:
        if step.get("status") in {"blocked", "cancelled"}:
            key = ("step", step.get("step_id"))
            if key in seen:
                continue
            seen.add(key)
            lessons.append(
                {
                    "kind": "avoid",
                    "lesson": step.get("summary")
                    or step.get("title")
                    or "A project step was blocked.",
                    "avoid_when": step.get("details")
                    or "Similar step is blocked or cancelled.",
                    "evidence_event_ids": [step.get("step_id")],
                    "trigger_keywords": trigger_keywords_from_text(
                        step.get("title", ""),
                        step.get("summary", ""),
                        step.get("details", ""),
                    )[:12],
                    "confidence": 0.7,
                }
            )
    for event in audit_events:
        event_type = event.get("event_type")
        if event_type in {"tool_failed"} or (
            event_type in {"tool_completed", "tool_event"}
            and str(event.get("status")) in {"failed", "blocked"}
        ):
            tool_name = event.get("tool_name") or "tool"
            key = ("tool", tool_name, event.get("summary"))
            if key in seen:
                continue
            seen.add(key)
            lessons.append(
                {
                    "kind": "avoid",
                    "lesson": f"Check prerequisites before using `{tool_name}`.",
                    "avoid_when": audit_event_text(event)
                    or f"{tool_name} failed or was blocked.",
                    "evidence_event_ids": [event.get("event_id")],
                    "trigger_keywords": trigger_keywords_from_text(
                        tool_name, audit_event_text(event)
                    )[:12],
                    "confidence": 0.65,
                }
            )
        elif is_user_correction(event):
            text = audit_event_text(event)
            key = ("correction", text[:120])
            if key in seen:
                continue
            seen.add(key)
            lessons.append(
                {
                    "kind": "user_correction",
                    "lesson": compact_audit_value(text, limit=500),
                    "avoid_when": "Similar user correction appears in a future project.",
                    "evidence_event_ids": [event.get("event_id")],
                    "trigger_keywords": trigger_keywords_from_text(text)[:12],
                    "confidence": 0.75,
                }
            )
    completed = [
        step
        for step in project.get("steps") or []
        if step.get("status") == "completed" and step.get("summary")
    ][-5:]
    for step in completed:
        key = ("success", step.get("step_id"))
        if key in seen:
            continue
        seen.add(key)
        lessons.append(
            {
                "kind": "positive",
                "lesson": step.get("summary"),
                "avoid_when": "",
                "evidence_event_ids": [step.get("step_id")],
                "trigger_keywords": trigger_keywords_from_text(
                    step.get("title", ""), step.get("summary", "")
                )[:12],
                "confidence": 0.55,
            }
        )
    return lessons[:20]


def build_project_retrospective_bundle(project: dict) -> dict:
    audit_events = read_project_audit_events(project)
    steps = project.get("steps") or []
    tool_events = project.get("tool_events") or []
    failed_or_blocked = [
        event
        for event in audit_events
        if event.get("event_type") in {"tool_failed", "assistant_error"}
        or str(event.get("status")) in {"failed", "blocked"}
    ]
    user_corrections = [event for event in audit_events if is_user_correction(event)]
    bundle = {
        "schema_version": 1,
        "project": {
            "uuid": project.get("uuid"),
            "code": project.get("code"),
            "title": project.get("title"),
            "goal": project.get("goal"),
            "status": project.get("status"),
            "created_at": project.get("created_at"),
            "closed_at": project.get("closed_at"),
            "workspace": project.get("workspace"),
        },
        "closure": project.get("closure") or {},
        "counts": {
            "steps": len(steps),
            "tool_events": len(tool_events),
            "audit_events": len(audit_events),
            "step_status": status_counts(steps),
        },
        "failed_or_blocked_events": failed_or_blocked[-30:],
        "user_corrections": user_corrections[-30:],
        "important_artifacts": collect_project_artifacts(project)[-40:],
        "recent_steps": steps[-20:],
        "recent_tool_events": tool_events[-40:],
        "lessons": build_retrospective_lessons(project, audit_events),
        "audit_log_path": str(audit_log_path(project)),
    }
    project["retrospective_input_path"] = str(retrospective_input_path(project))
    retrospective_input_path(project).write_text(
        json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return bundle


def tolerant_json_loads(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        if "Extra data" not in str(exc):
            raise
        obj, _end = json.JSONDecoder().raw_decode(text)
        return obj


def read_json(path: Path, default: dict) -> dict:
    if not path.exists():
        return default
    return tolerant_json_loads(path.read_text(encoding="utf-8"))


def load_index() -> dict:
    return read_json(
        index_path(),
        {
            "version": 1,
            "active_uuid": None,
            "code_to_uuid": {},
            "projects": {},
            "created_at": utc_now(),
            "updated_at": utc_now(),
        },
    )


def save_index(index: dict) -> None:
    index["updated_at"] = utc_now()
    atomic_write_json(index_path(), index)


def slugify_code(value: str) -> str:
    text = re.sub(r"[^\w]+", "-", value.strip(), flags=re.UNICODE).strip("-_")
    text = re.sub(r"-{2,}", "-", text)
    return (text or "project").upper()[:36]


def random_project_code() -> str:
    return f"PROJECT-{secrets.token_hex(3).upper()}"


PROJECT_EMOJIS = [
    "🚀",
    "⚡",
    "🧭",
    "🦈",
    "🐉",
    "🛠️",
    "🔥",
    "🌙",
    "⭐",
    "🎯",
    "🧪",
    "💎",
]


def append_project_emoji(title: str) -> str:
    if any(emoji in title for emoji in PROJECT_EMOJIS):
        return title
    return f"{title} {secrets.choice(PROJECT_EMOJIS)}"


def display_project_title(params: dict, code: str) -> str:
    base = str(params.get("title") or code)
    return append_project_emoji(base)


def derive_code(params: dict) -> str:
    source = params.get("code") or params.get("title")
    return slugify_code(str(source)) if source else random_project_code()


def project_dir(project_uuid: str, workspace_root: str | None = None) -> Path:
    root = (
        Path(workspace_root).expanduser()
        if workspace_root
        else projects_root() / "workspaces"
    )
    return root / project_uuid


def project_file(project_uuid: str) -> Path:
    index = load_index()
    meta = index.get("projects", {}).get(project_uuid) or {}
    workspace = meta.get("workspace")
    if workspace:
        return Path(workspace) / "project.json"
    return project_dir(project_uuid) / "project.json"


def load_project_by_uuid(project_uuid: str) -> dict:
    path = project_file(project_uuid)
    if not path.exists():
        raise FileNotFoundError(f"Project record not found: {project_uuid}")
    return tolerant_json_loads(path.read_text(encoding="utf-8"))


def save_project(project: dict) -> None:
    path = Path(project["record_path"])
    project["updated_at"] = utc_now()
    atomic_write_json(path, project)


def resolve_uuid(*, code: str | None = None, project_uuid: str | None = None) -> str:
    if project_uuid:
        return project_uuid
    if not code:
        raise ValueError("Either code or uuid is required")
    index = load_index()
    found = index.get("code_to_uuid", {}).get(code)
    if not found:
        found = index.get("code_to_uuid", {}).get(code.upper())
    if not found:
        raise KeyError(f"Unknown project code: {code}")
    return found


def status_counts(steps: list[dict]) -> dict:
    counts = {
        "planned": 0,
        "in_progress": 0,
        "blocked": 0,
        "completed": 0,
        "cancelled": 0,
    }
    for step in steps:
        status = step.get("status") or "planned"
        counts[status] = counts.get(status, 0) + 1
    return counts


def normalize_step_title(title: str) -> str:
    text = (title or "").strip().lower()
    for suffix in [" 完成", " completed", " done", " finished"]:
        if text.endswith(suffix):
            text = text[: -len(suffix)].strip()
    return re.sub(r"\s+", " ", text)


def step_workflow_ids(step: dict) -> set[str]:
    ids = set()
    for ref in step.get("tool_refs") or []:
        if isinstance(ref, dict) and ref.get("workflow_id"):
            ids.add(str(ref["workflow_id"]))
    return ids


def find_existing_step(steps: list[dict], params: dict) -> dict | None:
    if params.get("step_id"):
        return next(
            (step for step in steps if step.get("step_id") == params.get("step_id")),
            None,
        )
    incoming_refs = params.get("tool_refs") or []
    incoming_workflow_ids = {
        str(ref["workflow_id"])
        for ref in incoming_refs
        if isinstance(ref, dict) and ref.get("workflow_id")
    }
    if incoming_workflow_ids:
        for step in reversed(steps):
            if step_workflow_ids(step) & incoming_workflow_ids:
                return step
    wanted_title = normalize_step_title(params.get("title") or "")
    if wanted_title:
        for step in reversed(steps):
            if normalize_step_title(step.get("title") or "") == wanted_title:
                return step
    return None


def lifecycle_step(
    *,
    step_id: str,
    title: str,
    status: str,
    summary: str,
    details: str,
    at: str,
    artifacts: list[dict] | None = None,
    tool_refs: list[dict] | None = None,
) -> dict:
    return {
        "step_id": step_id,
        "title": title,
        "status": status,
        "summary": summary,
        "details": details,
        "artifacts": artifacts or [],
        "tool_refs": tool_refs or [],
        "notes": "",
        "created_at": at,
        "updated_at": at,
    }


def project_summary(project: dict, include_steps: bool = True) -> dict:
    steps = project.get("steps", [])
    payload = {
        "uuid": project["uuid"],
        "code": project["code"],
        "title": project.get("title"),
        "goal": project.get("goal"),
        "status": project.get("status"),
        "workspace": project.get("workspace"),
        "audit_log_path": project.get("audit_log_path") or str(audit_log_path(project)),
        "retrospective_input_path": project.get("retrospective_input_path")
        or str(retrospective_input_path(project)),
        "created_at": project.get("created_at"),
        "updated_at": project.get("updated_at"),
        "closed_at": project.get("closed_at"),
        "step_counts": status_counts(steps),
        "current_step": next(
            (
                step
                for step in reversed(steps)
                if step.get("status") in {"in_progress", "blocked"}
            ),
            steps[-1] if steps else None,
        ),
    }
    if include_steps:
        payload["steps"] = steps
        payload["tool_events"] = project.get("tool_events") or []
    return payload


def project_progress_card(project: dict) -> dict:
    steps = project.get("steps") or []
    current = next(
        (
            step
            for step in reversed(steps)
            if step.get("status") in {"in_progress", "blocked"}
        ),
        steps[-1] if steps else None,
    )
    return {
        "code": project.get("code"),
        "title": project.get("title"),
        "goal": project.get("goal"),
        "status": project.get("status"),
        "workspace": project.get("workspace"),
        "audit_log_path": project.get("audit_log_path") or str(audit_log_path(project)),
        "retrospective_input_path": project.get("retrospective_input_path")
        or str(retrospective_input_path(project)),
        "current_step": current,
        "step_counts": status_counts(steps),
        "recent_steps": steps[-8:],
        "goal_history": project.get("goal_history") or [],
        "report_path": project.get("report_path"),
        "instructions": (
            "Before running VAOForce tools inside this active project, use this card to understand "
            "the current goal, latest step, artifacts, and unresolved blockers. Record meaningful "
            "new progress with ProjectMgr.record_project_step."
        ),
    }


def render_project_report(project: dict) -> str:
    close = project.get("closure") or {}
    bundle_path = retrospective_input_path(project)
    if bundle_path.exists():
        try:
            bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            bundle = build_project_retrospective_bundle(project)
    else:
        bundle = build_project_retrospective_bundle(project)
    counts = bundle.get("counts") or {}
    lessons = bundle.get("lessons") or []
    failed = bundle.get("failed_or_blocked_events") or []
    corrections = bundle.get("user_corrections") or []
    artifacts = bundle.get("important_artifacts") or []

    lines = [
        f"# Project Retrospective: {project.get('code')}",
        "",
        "## Outcome",
        "",
        f"- Title: {project.get('title') or project.get('code')}",
        f"- Goal achieved: {close.get('goal_achieved')}",
        f"- Workspace: `{project.get('workspace')}`",
        f"- Audit log: `{audit_log_path(project)}`",
        f"- Retrospective input: `{retrospective_input_path(project)}`",
        "",
        close.get("outcome_summary")
        or "Project is still active or no outcome summary was recorded.",
        "",
        "## Evidence Summary",
        "",
        f"- Progress records: {counts.get('steps', 0)}",
        f"- Tool events: {counts.get('tool_events', 0)}",
        f"- Audit events: {counts.get('audit_events', 0)}",
        f"- Failed/blocked audit events: {len(failed)}",
        f"- User corrections/feedback signals: {len(corrections)}",
        "",
        "## What Worked",
        "",
    ]
    positive_lessons = [
        lesson for lesson in lessons if lesson.get("kind") == "positive"
    ]
    if positive_lessons:
        lines.extend(f"- {lesson.get('lesson')}" for lesson in positive_lessons[:8])
    else:
        completed = [
            step
            for step in project.get("steps", [])
            if step.get("status") == "completed"
        ][-5:]
        lines.extend(
            f"- {step.get('summary') or step.get('title')}"
            for step in completed
            if step.get("summary") or step.get("title")
        )
    if not lines[-1].startswith("-"):
        lines.append(
            "- No successful reusable pattern was identified deterministically."
        )
    lines.extend(["", "## What Failed Or Blocked Progress", ""])
    if failed:
        for event in failed[:12]:
            text = audit_event_text(event)
            label = (
                event.get("tool_name")
                or event.get("event_type")
                or event.get("event_id")
            )
            lines.append(f"- `{label}`: {compact_audit_value(text, 300)}")
    else:
        unmet = close.get("unmet_reasons") or []
        lines.extend(f"- {item}" for item in unmet)
    if not (failed or close.get("unmet_reasons")):
        lines.append("- No explicit failed or blocked event was identified.")

    lines.extend(["", "## User Reactions And Corrections", ""])
    if corrections:
        for event in corrections[:12]:
            lines.append(f"- {compact_audit_value(audit_event_text(event), 320)}")
    elif close.get("user_note") or close.get("message_to_project_manager"):
        if close.get("user_note"):
            lines.append(f"- Project note: {close.get('user_note')}")
        if close.get("message_to_project_manager"):
            lines.append(
                f"- Message to ProjectMgr: {close.get('message_to_project_manager')}"
            )
    else:
        lines.append("- No explicit user correction was identified.")

    lines.extend(["", "## Artifacts Produced", ""])
    if artifacts:
        for artifact in artifacts[:16]:
            path = artifact.get("path") or artifact.get("report_path") or ""
            desc = (
                artifact.get("description")
                or artifact.get("kind")
                or artifact.get("step_title")
                or "artifact"
            )
            lines.append(f"- `{path}` - {desc}")
    else:
        lines.append("- No artifact paths were recorded.")

    lines.extend(["", "## Reusable Lessons", ""])
    reusable = [
        lesson for lesson in lessons if lesson.get("kind") != "positive"
    ] or lessons
    if reusable:
        for lesson in reusable[:12]:
            lines.append(f"- {lesson.get('lesson')}")
            if lesson.get("avoid_when"):
                lines.append(f"  - Watch for: {lesson.get('avoid_when')}")
    else:
        lines.append("- No reusable lesson was extracted deterministically.")

    next_steps = close.get("next_steps") or []
    if next_steps:
        lines.extend(["", "## Follow-up Recommendations", ""])
        lines.extend(f"- {item}" for item in next_steps)

    lines.extend(
        [
            "",
            "## Raw Records",
            "",
            f"- Full audit log: `{audit_log_path(project)}`",
            f"- Retrospective bundle: `{retrospective_input_path(project)}`",
            "- The raw project card steps and tool events remain in `project.json` and Project History UI.",
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def write_project_report(project: dict) -> Path:
    path = Path(project["workspace"]) / "project_report.md"
    path.write_text(render_project_report(project), encoding="utf-8")
    return path


def create_project(params, **kwargs):
    del kwargs
    if not params.get("confirmed"):
        return json.dumps(
            {
                "success": False,
                "error": "Project creation requires explicit UI confirmation.",
            },
            ensure_ascii=False,
        )
    index = load_index()
    active_uuid = index.get("active_uuid")
    if active_uuid and not params.get("allow_replace_active"):
        active = load_project_by_uuid(active_uuid)
        return json.dumps(
            {
                "success": False,
                "error": "Another project is already active. Close or terminate it before creating a new project.",
                "active_project": project_summary(active, include_steps=False),
            },
            ensure_ascii=False,
        )

    code = derive_code(params)
    if code in index.get("code_to_uuid", {}):
        return json.dumps(
            {"success": False, "error": f"Project code already exists: {code}"},
            ensure_ascii=False,
        )

    project_uuid = str(uuid.uuid4())
    workspace = project_dir(project_uuid, params.get("workspace_root"))
    workspace.mkdir(parents=True, exist_ok=True)
    now = utc_now()
    title = display_project_title(params, code)
    project = {
        "uuid": project_uuid,
        "code": code,
        "title": title,
        "description": params.get("description") or "",
        "goal": params["goal"],
        "status": "active",
        "tags": params.get("tags") or [],
        "metadata": params.get("metadata") or {},
        "workspace": str(workspace),
        "record_path": str(workspace / "project.json"),
        "report_path": str(workspace / "project_report.md"),
        "audit_log_path": str(workspace / "project_audit.jsonl"),
        "retrospective_input_path": str(workspace / "project_retrospective_input.json"),
        "steps": [
            lifecycle_step(
                step_id="project-created",
                title="Project created",
                status="completed",
                summary=f"Project `{code}` was created.",
                details=(
                    f"Goal: {params['goal']}. "
                    f"Confirmation: {params.get('confirmation_summary') or ''}"
                ),
                at=now,
                artifacts=[],
                tool_refs=[{"tool": "ProjectMgr.create_project"}],
            )
        ],
        "goal_history": [
            {
                "changed_at": now,
                "old_goal": None,
                "new_goal": params["goal"],
                "reason": "Initial project goal.",
            }
        ],
        "created_at": now,
        "updated_at": now,
        "closed_at": None,
    }
    save_project(project)
    append_project_audit_event(
        project,
        {
            "event_type": "project_created",
            "summary": f"Project `{code}` was created.",
            "goal": params["goal"],
            "confirmation_summary": params.get("confirmation_summary") or "",
        },
    )
    save_project(project)
    write_project_report(project)

    index.setdefault("code_to_uuid", {})[code] = project_uuid
    index.setdefault("projects", {})[project_uuid] = {
        "code": code,
        "title": project["title"],
        "status": "active",
        "workspace": str(workspace),
        "record_path": project["record_path"],
        "report_path": project["report_path"],
        "audit_log_path": project["audit_log_path"],
        "retrospective_input_path": project["retrospective_input_path"],
        "created_at": now,
        "updated_at": now,
    }
    index["active_uuid"] = project_uuid
    save_index(index)
    return json.dumps(
        {"success": True, "project": project_summary(project)}, ensure_ascii=False
    )


def get_project(params, **kwargs):
    del kwargs
    try:
        project_uuid = resolve_uuid(
            code=params.get("code"), project_uuid=params.get("uuid")
        )
        project = load_project_by_uuid(project_uuid)
        return json.dumps(
            {
                "success": True,
                "project": project_summary(project, params.get("include_steps", True)),
            },
            ensure_ascii=False,
        )
    except Exception as exc:
        return json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False)


def get_active_project(params=None, **kwargs):
    del params, kwargs
    index = load_index()
    active_uuid = index.get("active_uuid")
    if not active_uuid:
        return json.dumps({"success": True, "active_project": None}, ensure_ascii=False)
    try:
        project = load_project_by_uuid(active_uuid)
    except FileNotFoundError as exc:
        return json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False)
    return json.dumps(
        {"success": True, "active_project": project_summary(project)},
        ensure_ascii=False,
    )


def get_project_progress_card(params=None, **kwargs):
    del params, kwargs
    index = load_index()
    active_uuid = index.get("active_uuid")
    if not active_uuid:
        return json.dumps({"success": True, "progress_card": None}, ensure_ascii=False)
    try:
        project = load_project_by_uuid(active_uuid)
        return json.dumps(
            {"success": True, "progress_card": project_progress_card(project)},
            ensure_ascii=False,
        )
    except Exception as exc:
        return json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False)


def list_projects(params, **kwargs):
    del kwargs
    index = load_index()
    requested = params.get("status", "active")
    limit = int(params.get("limit", 50))
    projects = []
    for project_uuid, meta in index.get("projects", {}).items():
        if requested != "all" and meta.get("status") != requested:
            continue
        item = dict(meta)
        item["uuid"] = project_uuid
        item["is_active"] = index.get("active_uuid") == project_uuid
        projects.append(item)
    projects.sort(key=lambda item: item.get("updated_at") or "", reverse=True)
    return json.dumps(
        {"success": True, "projects": projects[:limit]}, ensure_ascii=False
    )


def restart_project(params, **kwargs):
    del kwargs
    if not params.get("confirmed_by_user"):
        return json.dumps(
            {
                "success": False,
                "error": "Restarting a project requires explicit user confirmation.",
            },
            ensure_ascii=False,
        )
    index = load_index()
    if index.get("active_uuid"):
        return json.dumps(
            {
                "success": False,
                "error": "Another project is already active. Close it before restarting a project.",
            },
            ensure_ascii=False,
        )
    try:
        project_uuid = resolve_uuid(code=params.get("code"))
        project = load_project_by_uuid(project_uuid)
        report_path = Path(project.get("report_path") or "")
        has_final_summary = bool(project.get("closure")) and report_path.exists()
        if has_final_summary:
            raise ValueError(
                "Project already has a final summary/report and cannot be restarted."
            )
        now = utc_now()
        project["status"] = "active"
        project["closed_at"] = None
        project.setdefault("restart_history", []).append(
            {
                "restarted_at": now,
                "reason": params.get("reason") or "Project restarted by user.",
            }
        )
        project.setdefault("steps", []).append(
            {
                "step_id": f"step-{len(project.get('steps') or []) + 1:03d}",
                "title": "Project restarted",
                "status": "in_progress",
                "summary": params.get("reason") or "Project was reactivated.",
                "details": "ProjectMgr read the project record and restored it as the active project.",
                "artifacts": [
                    {"path": project.get("record_path"), "kind": "project_record"}
                ],
                "tool_refs": [],
                "notes": "",
                "created_at": now,
                "updated_at": now,
            }
        )
        save_project(project)
        meta = index.get("projects", {}).get(project_uuid)
        if meta:
            meta["status"] = "active"
            meta["updated_at"] = now
            meta.pop("closed_at", None)
        index["active_uuid"] = project_uuid
        save_index(index)
        return json.dumps(
            {
                "success": True,
                "project": project_summary(project),
                "progress_card": project_progress_card(project),
            },
            ensure_ascii=False,
        )
    except Exception as exc:
        return json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False)


def update_project_goal(params, **kwargs):
    del kwargs
    reason = (params.get("reason") or "").strip()
    if not reason:
        return json.dumps(
            {"success": False, "error": "Goal change reason is required."},
            ensure_ascii=False,
        )
    try:
        project_uuid = resolve_uuid(code=params.get("code"))
        project = load_project_by_uuid(project_uuid)
        if project.get("status") != "active":
            raise ValueError("Cannot update goal for a closed project")
        old_goal = project.get("goal")
        project["goal"] = params["new_goal"]
        project.setdefault("goal_history", []).append(
            {
                "changed_at": utc_now(),
                "old_goal": old_goal,
                "new_goal": params["new_goal"],
                "reason": reason,
            }
        )
        save_project(project)
        write_project_report(project)
        return json.dumps(
            {"success": True, "project": project_summary(project)}, ensure_ascii=False
        )
    except Exception as exc:
        return json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False)


def record_project_step(params, **kwargs):
    del kwargs
    try:
        project_uuid = resolve_uuid(code=params.get("code"))
        project = load_project_by_uuid(project_uuid)
        if project.get("status") != "active":
            raise ValueError("Cannot record steps on a closed project")
        steps = project.setdefault("steps", [])
        existing = find_existing_step(steps, params)
        step_id = (
            params.get("step_id")
            or (existing or {}).get("step_id")
            or f"step-{len(steps) + 1:03d}"
        )
        now = utc_now()
        payload = {
            "step_id": step_id,
            "title": params["title"],
            "status": params.get("status") or "planned",
            "summary": params.get("summary") or "",
            "details": params.get("details") or "",
            "artifacts": params.get("artifacts") or [],
            "tool_refs": params.get("tool_refs") or [],
            "notes": params.get("notes") or "",
            "updated_at": now,
        }
        if existing:
            existing.update(payload)
            existing.setdefault("created_at", now)
        else:
            payload["created_at"] = now
            steps.append(payload)
        save_project(project)
        report_path = write_project_report(project)
        return json.dumps(
            {
                "success": True,
                "project": project_summary(project),
                "step": existing or payload,
                "report_path": str(report_path),
            },
            ensure_ascii=False,
        )
    except Exception as exc:
        return json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False)


def record_project_tool_event(params, **kwargs):
    del kwargs
    tool_name = params.get("tool_name")
    if not tool_name:
        return json.dumps(
            {"success": False, "error": "Missing required parameter: tool_name"},
            ensure_ascii=False,
        )
    if str(tool_name).startswith("ProjectMgr.") or tool_name in {
        "create_project",
        "get_active_project",
        "get_project_progress_card",
        "get_project",
        "list_projects",
        "restart_project",
        "update_project_goal",
        "record_project_step",
        "record_project_tool_event",
        "close_project",
        "consolidate_project_experiences",
        "recall_project_experience",
        "speak_to_project_manager",
        "talk_to_project_manager",
        "use_project_experience",
        "rate_project_experience",
    }:
        return json.dumps({"success": True, "skipped": True}, ensure_ascii=False)
    try:
        index = load_index()
        active_uuid = index.get("active_uuid")
        if not active_uuid:
            return json.dumps({"success": True, "skipped": True}, ensure_ascii=False)
        project = load_project_by_uuid(active_uuid)
        event = {
            "event_id": params.get("event_id") or f"tool-{uuid.uuid4().hex[:10]}",
            "tool_name": tool_name,
            "status": params.get("status") or "unknown",
            "summary": params.get("summary") or "",
            "details": params.get("details") or {},
            "duration_ms": params.get("duration_ms"),
            "recorded_at": utc_now(),
        }
        events = project.setdefault("tool_events", [])
        existing = next(
            (
                item
                for item in reversed(events)
                if item.get("event_id") == event["event_id"]
                and item.get("tool_name") == event["tool_name"]
                and item.get("status") == event["status"]
            ),
            None,
        )
        if existing:
            existing.update(event)
        else:
            events.append(event)
        save_project(project)
        return json.dumps(
            {
                "success": True,
                "project_code": project.get("code"),
                "event": event,
            },
            ensure_ascii=False,
        )
    except Exception as exc:
        return json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False)


def close_project(params, **kwargs):
    del kwargs
    if not params.get("confirmed_by_user"):
        return json.dumps(
            {
                "success": False,
                "error": "Project closure requires explicit user confirmation.",
            },
            ensure_ascii=False,
        )
    try:
        project_uuid = resolve_uuid(code=params.get("code"))
        project = load_project_by_uuid(project_uuid)
        now = utc_now()
        project["status"] = "closed"
        project["closed_at"] = now
        closure = {
            "closed_at": now,
            "goal_achieved": bool(params["goal_achieved"]),
            "outcome_summary": params["outcome_summary"],
            "unmet_reasons": params.get("unmet_reasons") or [],
            "next_steps": params.get("next_steps") or [],
            "user_note": params.get("user_note") or "",
            "message_to_project_manager": params.get("message_to_project_manager")
            or "",
        }
        project["closure"] = closure
        append_project_audit_event(
            project,
            {
                "event_type": "closure_request",
                "summary": params["outcome_summary"],
                "goal_achieved": bool(params["goal_achieved"]),
                "unmet_reasons": params.get("unmet_reasons") or [],
                "next_steps": params.get("next_steps") or [],
                "user_note": params.get("user_note") or "",
                "message_to_project_manager": params.get("message_to_project_manager")
                or "",
            },
        )
        steps = project.setdefault("steps", [])
        if not any(step.get("step_id") == "project-closed" for step in steps):
            steps.append(
                lifecycle_step(
                    step_id="project-closed",
                    title="Project closed",
                    status="completed",
                    summary=params["outcome_summary"],
                    details=(
                        f"Goal achieved: {bool(params['goal_achieved'])}. "
                        f"Unmet reasons: {', '.join(params.get('unmet_reasons') or []) or 'none'}."
                    ),
                    at=now,
                    artifacts=[],
                    tool_refs=[{"tool": "ProjectMgr.close_project"}],
                )
            )
        save_project(project)
        build_project_retrospective_bundle(project)
        save_project(project)
        report_path = write_project_report(project)
        archive_project_manager_message(project, closure)

        index = load_index()
        if index.get("active_uuid") == project_uuid:
            index["active_uuid"] = None
        meta = index.get("projects", {}).get(project_uuid)
        if meta:
            meta["status"] = "closed"
            meta["updated_at"] = now
            meta["closed_at"] = now
        save_index(index)
        consolidated_experiences = []
        try:
            consolidated = json.loads(
                consolidate_project_experiences({"min_closed_projects": 1})
            )
            consolidated_experiences = consolidated.get("created") or []
        except Exception:
            consolidated_experiences = []
        return json.dumps(
            {
                "success": True,
                "project": project_summary(project),
                "report_path": str(report_path),
                "markdown_report": report_path.read_text(encoding="utf-8"),
                "consolidated_experiences": consolidated_experiences,
            },
            ensure_ascii=False,
        )
    except Exception as exc:
        return json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False)


def consolidate_project_experiences(params, **kwargs):
    del kwargs
    index = load_index()
    db = load_experience_db()
    known_keys = {
        (exp.get("source_project_code"), exp.get("summary"))
        for exp in db.get("experiences", [])
    }
    created = []
    min_closed = int(params.get("min_closed_projects") or 1)
    closed_projects = [
        (project_uuid, meta)
        for project_uuid, meta in index.get("projects", {}).items()
        if meta.get("status") == "closed"
    ]
    if len(closed_projects) < min_closed:
        return json.dumps(
            {
                "success": True,
                "created": [],
                "manager": db["manager"],
                "message": "Not enough closed projects to consolidate yet.",
            },
            ensure_ascii=False,
        )
    for project_uuid, _meta in closed_projects:
        try:
            project = load_project_by_uuid(project_uuid)
        except FileNotFoundError:
            continue
        code = project.get("code")
        bundle = build_project_retrospective_bundle(project)
        lessons = bundle.get("lessons") or []
        if not lessons:
            closure = project.get("closure") or {}
            fallback = closure.get("outcome_summary") or ""
            lessons = [
                {"kind": "fallback", "lesson": fallback, "evidence_event_ids": []}
            ]
        for lesson_item in lessons[:8]:
            lesson = (lesson_item.get("lesson") or "").strip()
            if not lesson:
                continue
            key = (code, lesson)
            if key in known_keys:
                continue
            known_keys.add(key)
            exp = {
                "id": f"exp-{uuid.uuid4().hex[:10]}",
                "title": f"{code}: {lesson_item.get('kind') or 'project lesson'}",
                "summary": lesson,
                "lesson": lesson,
                "avoid_when": lesson_item.get("avoid_when") or "",
                "trigger_keywords": lesson_item.get("trigger_keywords") or [],
                "tags": list(
                    dict.fromkeys(
                        (params.get("tags") or []) + (project.get("tags") or [])
                    )
                ),
                "source_project_code": code,
                "source_project_uuid": project_uuid,
                "evidence_event_ids": lesson_item.get("evidence_event_ids") or [],
                "evidence": lesson_item.get("evidence_event_ids") or [],
                "confidence": lesson_item.get("confidence", 0.6),
                "kind": lesson_item.get("kind") or "lesson",
                "usage_count": 0,
                "score": 0,
                "created_at": utc_now(),
                "updated_at": utc_now(),
            }
            db.setdefault("experiences", []).append(exp)
            created.append(exp)
    db["xp"] = int(db.get("xp") or 0) + len(created) * 5
    save_experience_db(db)
    return json.dumps(
        {
            "success": True,
            "created": created,
            "manager": db["manager"],
            "experience_db_path": str(experience_path()),
        },
        ensure_ascii=False,
    )


def use_project_experience(params, **kwargs):
    del kwargs
    db = load_experience_db()
    limit = int(params.get("limit") or 3)
    current_query = params.get("query") or ""
    current_context = " ".join(params.get("tags") or [])
    recall_payload = json.loads(
        recall_project_experience(
            {
                "query": current_query,
                "context": current_context,
                "limit": limit,
            }
        )
    )
    selected = recall_payload.get("matches") or []
    usage_id = f"use-{uuid.uuid4().hex[:10]}"
    now = utc_now()
    selected_ids = {item.get("id") for item in selected}
    for collection_name in ("experiences", "user_project_feedback"):
        for exp in db.get(collection_name, []):
            if exp.get("id") in selected_ids:
                exp["usage_count"] = int(exp.get("usage_count") or 0) + 1
                exp["updated_at"] = now
    db.setdefault("usage_history", []).append(
        {
            "usage_id": usage_id,
            "query": current_query,
            "context": current_context,
            "scene": scene_snapshot(current_query, "", current_context),
            "experience_ids": [exp["id"] for exp in selected if exp.get("id")],
            "used_at": now,
            "awaiting_feedback": bool(selected),
        }
    )
    save_experience_db(db)
    return json.dumps(
        {
            "success": True,
            "usage_id": usage_id,
            "experiences": selected,
            "manager": db["manager"],
            "request_feedback": bool(selected),
            "feedback_prompt": "Please rate whether this ProjectMgr experience was helpful.",
        },
        ensure_ascii=False,
    )


def rate_project_experience(params, **kwargs):
    del kwargs
    db = load_experience_db()
    experience_id = params.get("experience_id")
    rating = params.get("rating")
    score = max(1, min(10, int(params.get("score") or 1)))
    collection_name = None
    experiences = db.get("experiences", [])
    feedback_items = db.get("user_project_feedback", [])
    exp = next((item for item in experiences if item.get("id") == experience_id), None)
    if exp:
        collection_name = "experiences"
    if not exp:
        exp = next(
            (item for item in feedback_items if item.get("id") == experience_id), None
        )
        if exp:
            collection_name = "user_project_feedback"
    if not exp:
        return json.dumps(
            {"success": False, "error": f"Unknown experience_id: {experience_id}"},
            ensure_ascii=False,
        )
    now = utc_now()
    usage = next(
        (
            item
            for item in db.get("usage_history", [])
            if params.get("usage_id") and item.get("usage_id") == params.get("usage_id")
        ),
        {},
    )
    current_scene = usage.get("scene") or scene_snapshot(
        usage.get("query") or params.get("query") or "",
        params.get("tool_name") or "",
        usage.get("context") or params.get("context") or "",
    )
    if rating == "negative":
        diff = scene_diff(current_scene, exp)
        exp["score"] = int(exp.get("score") or 0) - score
        exp["rejected_count"] = int(exp.get("rejected_count") or 0) + 1
        exp["confidence"] = max(0.05, float(exp.get("confidence") or 0.5) - 0.08)
        exp.setdefault("rejected_contexts", []).append(
            {
                "score": score,
                "feedback": params.get("feedback") or "",
                "scene_diff": diff,
                "guidance": (
                    "This experience was not helpful in the current scene. Future recall should compare "
                    "the current scene against this diff before triggering."
                ),
                "created_at": now,
            }
        )
        db.setdefault("avoid_records", []).append(
            {
                "id": f"avoid-{uuid.uuid4().hex[:10]}",
                "source_experience_id": exp.get("id"),
                "source_experience_title": exp.get("title"),
                "score": -score,
                "feedback": params.get("feedback") or "",
                "scene_diff": diff,
                "avoid_when": (
                    "Avoid recalling this experience when the current scene resembles "
                    "scene_diff.current_scene more than the original experience scene."
                ),
                "created_at": now,
            }
        )
        exp["updated_at"] = now
        db["xp"] = max(0, int(db.get("xp") or 0) - score)
        outcome = "recorded_context_mismatch_and_downranked_experience"
    else:
        exp["score"] = int(exp.get("score") or 0) + score
        exp["verified_count"] = int(exp.get("verified_count") or 0) + 1
        exp["confidence"] = min(1.0, float(exp.get("confidence") or 0.5) + 0.05)
        exp.setdefault("verified_contexts", []).append(
            {
                "score": score,
                "feedback": params.get("feedback") or "",
                "scene": current_scene,
                "created_at": now,
            }
        )
        existing_keywords = list(exp.get("trigger_keywords") or [])
        for keyword in current_scene.get("keywords") or []:
            if keyword not in existing_keywords:
                existing_keywords.append(keyword)
        exp["trigger_keywords"] = existing_keywords[:32]
        exp.setdefault("feedback", []).append(
            {
                "score": score,
                "feedback": params.get("feedback") or "",
                "scene": current_scene,
                "created_at": now,
            }
        )
        exp["updated_at"] = now
        db["xp"] = int(db.get("xp") or 0) + score
        outcome = "rewarded_experience"
    for usage in db.get("usage_history", []):
        if params.get("usage_id") and usage.get("usage_id") == params.get("usage_id"):
            usage["awaiting_feedback"] = False
            usage["feedback_at"] = now
            usage["rating"] = rating
            usage["score"] = score
            usage["feedback"] = params.get("feedback") or ""
            usage["rated_experience_id"] = experience_id
    save_experience_db(db)
    return json.dumps(
        {
            "success": True,
            "outcome": outcome,
            "manager": db["manager"],
            "experience_db_path": str(experience_path()),
        },
        ensure_ascii=False,
    )
