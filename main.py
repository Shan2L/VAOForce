from __future__ import annotations

import json
import mimetypes
import os
import subprocess
import sys
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

APP_DIR = Path(__file__).resolve().parent
PUBLIC_DIR = APP_DIR / "public"
PLUGIN_DIR = APP_DIR / ".hermes" / "plugins"
if str(PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(PLUGIN_DIR))
HERMES_AGENT_DIR = Path.home() / ".hermes" / "hermes-agent"
HERMES_AGENT_PYTHON = HERMES_AGENT_DIR / "venv" / "bin" / "python"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8787
DEFAULT_HERMES_BASE_URL = "http://127.0.0.1:8642/v1"
DEFAULT_MODEL = "hermes-agent"
DEFAULT_SESSION_ID = "vaoforce-web-chat"
ACTIVE_RUNS: dict[str, str] = {}
STOP_REQUESTED_SESSIONS: set[str] = set()


def vaoforce_home() -> Path:
    return Path(os.getenv("VAOFORCE_HOME", Path.home() / ".vaoforce")).expanduser()


def project_index_path() -> Path:
    return vaoforce_home() / "projects" / "project_index.json"


def tolerant_json_loads(text: str) -> dict[str, object]:
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        if "Extra data" not in str(exc):
            raise
        obj, _end = json.JSONDecoder().raw_decode(text)
        return obj


def get_active_project_snapshot() -> dict[str, object]:
    path = project_index_path()
    if not path.exists():
        return {"success": True, "active_project": None}
    try:
        index = tolerant_json_loads(path.read_text(encoding="utf-8"))
        active_uuid = index.get("active_uuid")
        if not active_uuid:
            return {"success": True, "active_project": None}
        meta = (index.get("projects") or {}).get(active_uuid) or {}
        record_path = meta.get("record_path")
        if not record_path:
            return {"success": True, "active_project": None}
        project = tolerant_json_loads(
            Path(str(record_path)).read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as exc:
        return {"success": False, "error": str(exc)}

    steps = project.get("steps") or []
    counts: dict[str, int] = {}
    for step in steps:
        status = str(step.get("status") or "planned")
        counts[status] = counts.get(status, 0) + 1
    current_step = next(
        (
            step
            for step in reversed(steps)
            if step.get("status") in {"in_progress", "blocked"}
        ),
        steps[-1] if steps else None,
    )
    return {
        "success": True,
        "active_project": {
            "uuid": project.get("uuid"),
            "code": project.get("code"),
            "title": project.get("title"),
            "goal": project.get("goal"),
            "status": project.get("status"),
            "workspace": project.get("workspace"),
            "report_path": project.get("report_path"),
            "audit_log_path": project.get("audit_log_path")
            or str(Path(str(project.get("workspace"))) / "project_audit.jsonl"),
            "retrospective_input_path": project.get("retrospective_input_path")
            or str(
                Path(str(project.get("workspace"))) / "project_retrospective_input.json"
            ),
            "created_at": project.get("created_at"),
            "updated_at": project.get("updated_at"),
            "current_step": current_step,
            "step_counts": counts,
            "steps": steps,
            "tool_events": project.get("tool_events") or [],
        },
    }


def get_hermes_base_url() -> str:
    return os.getenv("VAOFORCE_HERMES_BASE_URL", DEFAULT_HERMES_BASE_URL).rstrip("/")


def get_hermes_api_key() -> str:
    return (
        os.getenv("VAOFORCE_HERMES_API_KEY")
        or os.getenv("API_SERVER_KEY")
        or "local-dev-secret"
    )


def get_hermes_health_url() -> str:
    base_url = get_hermes_base_url()
    if base_url.endswith("/v1"):
        return f"{base_url[:-3]}/health"
    return f"{base_url}/health"


def get_hermes_api_root() -> str:
    base_url = get_hermes_base_url()
    return base_url[:-3] if base_url.endswith("/v1") else base_url


def request_json(
    url: str,
    *,
    payload: dict[str, object] | None = None,
    timeout: float = 180,
) -> tuple[int, dict[str, object]]:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {get_hermes_api_key()}",
    }
    if body is not None:
        headers["Content-Type"] = "application/json"

    request = Request(
        url, data=body, headers=headers, method="GET" if body is None else "POST"
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            response_body = response.read().decode("utf-8")
            return response.status, json.loads(response_body) if response_body else {}
    except HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        try:
            payload = json.loads(error_body)
        except json.JSONDecodeError:
            payload = {"error": error_body or exc.reason}
        return exc.code, payload
    except URLError as exc:
        return HTTPStatus.BAD_GATEWAY, {"error": str(exc.reason)}
    except TimeoutError:
        return HTTPStatus.GATEWAY_TIMEOUT, {"error": f"Timed out calling {url}"}


def hermes_compression_tip(session_id: str) -> str:
    if not session_id:
        return session_id
    try:
        if str(HERMES_AGENT_DIR) not in sys.path:
            sys.path.insert(0, str(HERMES_AGENT_DIR))
        from hermes_state import SessionDB

        db = SessionDB()
        try:
            return str(db.get_compression_tip(session_id) or session_id)
        finally:
            db.close()
    except Exception:
        return session_id


def run_hermes_slash_command(
    session_id: str, command: str, timeout: float = 240
) -> tuple[bool, dict[str, object]]:
    python_bin = (
        HERMES_AGENT_PYTHON if HERMES_AGENT_PYTHON.exists() else Path(sys.executable)
    )
    env = os.environ.copy()
    env.setdefault("HERMES_HOME", str(Path.home() / ".hermes"))
    try:
        process = subprocess.Popen(
            [
                str(python_bin),
                "-m",
                "tui_gateway.slash_worker",
                "--session-key",
                session_id,
            ],
            cwd=str(HERMES_AGENT_DIR),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except OSError as exc:
        return False, {"error": f"Failed to start Hermes slash worker: {exc}"}
    request_id = f"vaoforce-slash-{int(time.time() * 1000)}"
    request_payload = json.dumps({"id": request_id, "command": command}) + "\n"
    try:
        stdout, stderr = process.communicate(request_payload, timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        stdout, stderr = process.communicate()
        return False, {
            "error": f"Hermes slash command timed out: {command.split()[0] if command else '/'}",
            "stdout": stdout,
            "stderr": stderr,
        }

    if process.returncode != 0:
        return False, {
            "error": f"Hermes slash worker exited with {process.returncode}",
            "stdout": stdout,
            "stderr": stderr,
        }

    for line in stdout.splitlines():
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if payload.get("id") == request_id:
            return bool(payload.get("ok")), payload
    return False, {
        "error": "Hermes slash worker did not return a response",
        "stdout": stdout,
        "stderr": stderr,
    }


def is_supported_hermes_slash_command(text: str) -> bool:
    stripped = text.strip()
    if not stripped.startswith("/"):
        return False
    command = stripped.split(maxsplit=1)[0].lower()
    return command in {"/goal", "/subgoal"}


def slash_command_response_text(payload: dict[str, object]) -> str:
    for key in ("message", "text", "output", "result", "response"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, dict):
            for nested_key in ("message", "text", "output", "result"):
                nested = value.get(nested_key)
                if isinstance(nested, str) and nested.strip():
                    return nested.strip()
    return json.dumps(payload, ensure_ascii=False, indent=2)


def extract_stream_delta(payload: dict[str, object]) -> str:
    def text_from_content(value: object) -> str:
        if isinstance(value, str):
            return value
        if isinstance(value, list):
            parts: list[str] = []
            for item in value:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    text = (
                        item.get("text")
                        or item.get("content")
                        or item.get("output_text")
                    )
                    if isinstance(text, str):
                        parts.append(text)
            return "".join(parts)
        return ""

    output = payload.get("output")
    if isinstance(output, str):
        return output
    if isinstance(output, list):
        parts: list[str] = []
        for item in output:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "message" or item.get("role") == "assistant":
                parts.append(text_from_content(item.get("content")))
            elif item.get("type") in {"output_text", "text"}:
                text = item.get("text") or item.get("content")
                if isinstance(text, str):
                    parts.append(text)
        if any(parts):
            return "".join(parts)

    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        first_choice = choices[0]
        if isinstance(first_choice, dict):
            delta = first_choice.get("delta")
            if isinstance(delta, dict):
                content = delta.get("content")
                if isinstance(content, str):
                    return content
            message = first_choice.get("message")
            if isinstance(message, dict):
                content = message.get("content")
                if isinstance(content, str):
                    return content

    event_type = (
        payload.get("type") or payload.get("event") or payload.get("upstream_event")
    )
    if event_type in {
        "response.output_text.delta",
        "response.output_text.done",
        "output_text_delta",
        "output_text.done",
    }:
        delta = payload.get("delta") or payload.get("text")
        return delta if isinstance(delta, str) else ""
    return ""


def extract_system_and_last_user(messages: list[object]) -> tuple[str | None, str]:
    system_parts: list[str] = []
    last_user = ""
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        content = message.get("content")
        if isinstance(content, list):
            text = "".join(
                str(part.get("text") or part.get("content") or "")
                for part in content
                if isinstance(part, dict)
            )
        else:
            text = str(content or "")
        if role == "system" and text:
            system_parts.append(text)
        elif role == "user" and text:
            last_user = text
    return ("\n".join(system_parts) if system_parts else None), last_user


def ensure_session(session_id: str = DEFAULT_SESSION_ID) -> str:
    api_root = get_hermes_api_root()
    status, _payload = request_json(f"{api_root}/api/sessions/{session_id}")
    if 200 <= status < 300:
        return session_id
    status, payload = request_json(
        f"{api_root}/api/sessions",
        payload={
            "id": session_id,
            "title": f"VAOForce Web Chat {session_id[-8:]}",
            "model": DEFAULT_MODEL,
        },
    )
    if status not in {200, 201, 409}:
        raise RuntimeError(f"Failed to create Hermes session {session_id}: {payload}")
    return session_id


def delete_session(session_id: str) -> tuple[int, dict[str, object]]:
    request = Request(
        f"{get_hermes_api_root()}/api/sessions/{session_id}",
        headers={
            "Accept": "application/json",
            "Authorization": f"Bearer {get_hermes_api_key()}",
        },
        method="DELETE",
    )
    try:
        with urlopen(request, timeout=5) as response:
            response_body = response.read().decode("utf-8")
            return response.status, json.loads(response_body) if response_body else {}
    except HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        try:
            payload = json.loads(error_body)
        except json.JSONDecodeError:
            payload = {"error": error_body or exc.reason}
        return exc.code, payload
    except (URLError, TimeoutError) as exc:
        return HTTPStatus.BAD_GATEWAY, {"error": str(exc)}


class VAOForceChatHandler(BaseHTTPRequestHandler):
    server_version = "VAOForceChat/0.1"

    def do_GET(self) -> None:
        request_path = unquote(urlparse(self.path).path)
        if request_path in {"/", "/index.html"}:
            self.send_file(PUBLIC_DIR / "index.html")
            return
        if request_path == "/api/status":
            self.handle_status()
            return
        if request_path == "/api/project/active":
            self.handle_active_project()
            return
        if request_path == "/api/project/history":
            self.handle_project_history()
            return
        if request_path == "/api/session/list":
            self.handle_session_list()
            return
        if request_path == "/api/session/history":
            self.handle_session_history()
            return
        if request_path.startswith("/public/"):
            self.send_file(PUBLIC_DIR / request_path.removeprefix("/public/"))
            return
        public_asset = PUBLIC_DIR / request_path.removeprefix("/")
        if request_path != "/" and public_asset.is_file():
            self.send_file(public_asset)
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if self.path == "/api/chat":
            self.handle_chat()
            return
        if self.path == "/api/chat/stream":
            self.handle_chat_stream()
            return
        if self.path == "/api/chat/stop":
            self.handle_chat_stop()
            return
        if self.path == "/api/session/compress":
            self.handle_session_compress()
            return
        if self.path == "/api/session/create":
            self.handle_session_create()
            return
        if self.path == "/api/session/reset":
            self.handle_session_reset()
            return
        if self.path == "/api/project/experience/feedback":
            self.handle_experience_feedback()
            return
        if self.path == "/api/project/experience/recall":
            self.handle_experience_recall()
            return
        if self.path == "/api/project/tool-event":
            self.handle_project_tool_event()
            return
        if self.path == "/api/project/step":
            self.handle_project_step()
            return
        if self.path == "/api/project/speak":
            self.handle_project_speak()
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def handle_status(self) -> None:
        health_status, health_payload = request_json(get_hermes_health_url(), timeout=3)
        models_status, models_payload = request_json(
            f"{get_hermes_base_url()}/models", timeout=3
        )
        self.send_json(
            {
                "hermes_base_url": get_hermes_base_url(),
                "model": DEFAULT_MODEL,
                "health_ok": 200 <= health_status < 300,
                "health": health_payload,
                "models_ok": 200 <= models_status < 300,
                "models": models_payload,
            },
            status=HTTPStatus.OK,
        )

    def handle_active_project(self) -> None:
        payload = get_active_project_snapshot()
        status = (
            HTTPStatus.OK
            if payload.get("success")
            else HTTPStatus.INTERNAL_SERVER_ERROR
        )
        self.send_json(payload, status=status)

    def handle_project_history(self) -> None:
        payload = get_active_project_snapshot()
        if not payload.get("success") or not payload.get("active_project"):
            status = (
                HTTPStatus.OK
                if payload.get("success")
                else HTTPStatus.INTERNAL_SERVER_ERROR
            )
            self.send_json(payload, status=status)
            return
        project = payload["active_project"]
        self.send_json(
            {
                "success": True,
                "project": project,
                "steps": project.get("steps") or [],
                "tool_events": project.get("tool_events") or [],
            },
            status=HTTPStatus.OK,
        )

    def handle_experience_feedback(self) -> None:
        payload = self.read_json()
        try:
            from ProjectMgr.tool import (
                append_active_project_audit_event,
                rate_project_experience,
            )

            result = json.loads(rate_project_experience(payload))
            if result.get("success"):
                append_active_project_audit_event(
                    {
                        "event_type": "user_feedback",
                        "summary": "User rated a ProjectMgr experience.",
                        "payload": payload,
                        "result": result,
                    }
                )
            status = HTTPStatus.OK if result.get("success") else HTTPStatus.BAD_REQUEST
            self.send_json(result, status=status)
        except Exception as exc:
            self.send_json(
                {"success": False, "error": str(exc)},
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def handle_experience_recall(self) -> None:
        payload = self.read_json()
        try:
            from ProjectMgr.tool import recall_project_experience

            result = json.loads(recall_project_experience(payload))
            status = HTTPStatus.OK if result.get("success") else HTTPStatus.BAD_REQUEST
            self.send_json(result, status=status)
        except Exception as exc:
            self.send_json(
                {"success": False, "error": str(exc)},
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def handle_project_tool_event(self) -> None:
        payload = self.read_json()
        try:
            from ProjectMgr.tool import (
                append_active_project_audit_event,
                record_project_tool_event,
            )

            result = json.loads(record_project_tool_event(payload))
            if result.get("success") and not result.get("skipped"):
                status_value = str(payload.get("status") or "unknown")
                event_type = {
                    "started": "tool_started",
                    "completed": "tool_completed",
                    "failed": "tool_failed",
                }.get(status_value, "tool_event")
                append_active_project_audit_event(
                    {
                        "event_type": event_type,
                        "event_id": payload.get("event_id"),
                        "tool_name": payload.get("tool_name"),
                        "status": status_value,
                        "summary": payload.get("summary") or "",
                        "details": payload.get("details") or {},
                        "duration_ms": payload.get("duration_ms"),
                    }
                )
            status = HTTPStatus.OK if result.get("success") else HTTPStatus.BAD_REQUEST
            self.send_json(result, status=status)
        except Exception as exc:
            self.send_json(
                {"success": False, "error": str(exc)},
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def handle_project_step(self) -> None:
        payload = self.read_json()
        try:
            from ProjectMgr.tool import (
                append_active_project_audit_event,
                get_active_project,
                record_project_step,
            )

            if not payload.get("code"):
                active = json.loads(get_active_project({})).get("active_project")
                if not active:
                    self.send_json(
                        {"success": True, "skipped": True}, status=HTTPStatus.OK
                    )
                    return
                payload["code"] = active["code"]
            result = json.loads(record_project_step(payload))
            if result.get("success") and not result.get("skipped"):
                append_active_project_audit_event(
                    {
                        "event_type": "project_step",
                        "step_id": payload.get("step_id"),
                        "title": payload.get("title"),
                        "status": payload.get("status"),
                        "summary": payload.get("summary") or "",
                        "details": payload.get("details") or "",
                    }
                )
            status = HTTPStatus.OK if result.get("success") else HTTPStatus.BAD_REQUEST
            self.send_json(result, status=status)
        except Exception as exc:
            self.send_json(
                {"success": False, "error": str(exc)},
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def handle_project_speak(self) -> None:
        payload = self.read_json()
        try:
            from ProjectMgr.tool import (
                append_active_project_audit_event,
                talk_to_project_manager,
            )

            result = json.loads(talk_to_project_manager(payload))
            if result.get("success"):
                append_active_project_audit_event(
                    {
                        "event_type": "user_feedback",
                        "summary": "User sent a direct note to ProjectMgr.",
                        "message": payload.get("message"),
                        "context": payload.get("context"),
                        "result": result,
                    }
                )
            status = HTTPStatus.OK if result.get("success") else HTTPStatus.BAD_REQUEST
            self.send_json(result, status=status)
        except Exception as exc:
            self.send_json(
                {"success": False, "error": str(exc)},
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def handle_chat(self) -> None:
        payload = self.read_json()
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            self.send_json(
                {"error": "messages must be a non-empty list"},
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        status, response_payload = request_json(
            f"{get_hermes_base_url()}/chat/completions",
            payload={
                "model": payload.get("model") or DEFAULT_MODEL,
                "messages": messages,
                "stream": False,
            },
        )
        self.send_json(response_payload, status=status)

    def handle_chat_stream(self) -> None:
        payload = self.read_json()
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            self.send_json(
                {"error": "messages must be a non-empty list"},
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        system_prompt, user_message = extract_system_and_last_user(messages)
        if not user_message:
            self.send_json(
                {"error": "last user message is empty"}, status=HTTPStatus.BAD_REQUEST
            )
            return

        try:
            from ProjectMgr.tool import append_active_project_audit_event

            user_event_type = "user_message"
            if user_message.startswith("VAOFORCE_CONFIRM_EXECUTION"):
                user_event_type = "confirmation_approved"
            elif user_message.startswith("VAOFORCE_CANCEL_EXECUTION"):
                user_event_type = "confirmation_cancelled"
            append_active_project_audit_event(
                {
                    "event_type": user_event_type,
                    "summary": user_message.splitlines()[0][:240],
                    "content": user_message,
                    "session_id": str(payload.get("session_id") or DEFAULT_SESSION_ID),
                }
            )
        except Exception:
            pass

        session_id = str(payload.get("session_id") or DEFAULT_SESSION_ID)
        STOP_REQUESTED_SESSIONS.discard(session_id)

        upstream_payload = {
            "model": DEFAULT_MODEL,
            "input": user_message,
            "session_id": session_id,
        }
        if system_prompt:
            upstream_payload["instructions"] = system_prompt
        use_runs = bool(payload.get("use_runs"))

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        client_disconnected = False

        def send_event(event: dict[str, object]) -> bool:
            nonlocal client_disconnected
            if client_disconnected or session_id in STOP_REQUESTED_SESSIONS:
                return False
            event = dict(event)
            event.setdefault("server_time_ms", int(time.time() * 1000))
            body = f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode("utf-8")
            try:
                self.wfile.write(body)
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError):
                client_disconnected = True
                return False

        assistant_chunks: list[str] = []
        active_run_id: str | None = None

        def flush_assistant_audit() -> None:
            if not assistant_chunks:
                return
            try:
                from ProjectMgr.tool import append_active_project_audit_event

                assistant_text = "".join(assistant_chunks).strip()
                if assistant_text:
                    append_active_project_audit_event(
                        {
                            "event_type": "assistant_message",
                            "summary": assistant_text[:240],
                            "content": assistant_text,
                            "session_id": session_id,
                        }
                    )
                assistant_chunks.clear()
            except Exception:
                pass

        if is_supported_hermes_slash_command(user_message):
            success, response_payload = run_hermes_slash_command(
                session_id, user_message
            )
            message_text = slash_command_response_text(response_payload)
            if success:
                assistant_chunks.append(message_text)
                send_event(
                    {
                        "type": "event",
                        "payload": {
                            "upstream_event": "slash_command.completed",
                            "command": user_message.split(maxsplit=1)[0],
                            "response": response_payload,
                        },
                    }
                )
                send_event({"type": "delta", "content": message_text})
                flush_assistant_audit()
                send_event({"type": "done"})
                return

            send_event(
                {
                    "type": "event",
                    "payload": {
                        "upstream_event": "slash_command.failed",
                        "command": user_message.split(maxsplit=1)[0],
                        "response": response_payload,
                    },
                }
            )
            send_event({"type": "error", "message": message_text})
            return

        def normalize_run_event(
            event_payload: dict[str, object], event_name: str | None
        ) -> dict[str, object]:
            if event_name and "upstream_event" not in event_payload:
                event_payload["upstream_event"] = event_name
            return event_payload

        def handle_upstream_event(
            event_name: str | None, data_lines: list[str]
        ) -> bool:
            if session_id in STOP_REQUESTED_SESSIONS:
                flush_assistant_audit()
                send_event({"type": "done"})
                return True
            data = "\n".join(data_lines).strip()
            if not data:
                return False
            if data == "[DONE]":
                flush_assistant_audit()
                send_event({"type": "done"})
                return True
            try:
                event_payload = json.loads(data)
            except json.JSONDecodeError:
                send_event({"type": "raw", "content": data})
                return False

            if not isinstance(event_payload, dict):
                send_event({"type": "event", "payload": event_payload})
                return False

            event_payload = normalize_run_event(event_payload, event_name)
            event_type = str(
                event_payload.get("type")
                or event_payload.get("event")
                or event_payload.get("upstream_event")
                or event_name
                or ""
            )

            if event_type in {
                "assistant.delta",
                "response.output_text.delta",
                "output_text_delta",
            }:
                delta = event_payload.get("delta")
                if isinstance(delta, str):
                    assistant_chunks.append(delta)
                    send_event({"type": "delta", "content": delta})
                    return False

            if event_type in {"response.output_text.done", "output_text.done"}:
                delta = extract_stream_delta(event_payload)
                if delta and not assistant_chunks:
                    assistant_chunks.append(delta)
                    send_event({"type": "delta", "content": delta})
                return False

            if event_type in {"run.cancelled", "run.canceled"}:
                send_event({"type": "event", "payload": event_payload})
                flush_assistant_audit()
                send_event({"type": "done"})
                return True

            if event_type in {"run.failed", "response.failed"}:
                send_event({"type": "event", "payload": event_payload})
                flush_assistant_audit()
                error_message = (
                    event_payload.get("error")
                    or event_payload.get("last_error")
                    or event_payload.get("message")
                    or event_type
                )
                send_event({"type": "error", "message": error_message})
                return True

            if event_type in {"run.completed", "response.completed"}:
                delta = extract_stream_delta(event_payload)
                if delta and not assistant_chunks:
                    assistant_chunks.append(delta)
                    send_event({"type": "delta", "content": delta})
                # Terminal response/run events are lifecycle metadata. Do not
                # render them as generic UI cards after emitting final text.
                send_event({"type": "event", "payload": event_payload})
                flush_assistant_audit()
                send_event({"type": "done"})
                return True

            if event_type in {
                "tool.started",
                "tool.completed",
                "tool.failed",
                "tool.progress",
                "run.started",
                "assistant.completed",
                "message.started",
            }:
                send_event({"type": "event", "payload": event_payload})
                return False

            delta = extract_stream_delta(event_payload)
            if delta:
                assistant_chunks.append(delta)
                send_event({"type": "delta", "content": delta})
            else:
                send_event({"type": "event", "payload": event_payload})
            return False

        def stream_sse_response(request: Request) -> None:
            with urlopen(request, timeout=180) as response:
                event_name: str | None = None
                data_lines: list[str] = []
                for raw_line in response:
                    if client_disconnected or session_id in STOP_REQUESTED_SESSIONS:
                        return
                    line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                    if not line:
                        if handle_upstream_event(event_name, data_lines):
                            return
                        event_name = None
                        data_lines = []
                        continue
                    if line.startswith("event:"):
                        event_name = line.removeprefix("event:").strip()
                        continue
                    if line.startswith("data:"):
                        data_lines.append(line.removeprefix("data:").lstrip())
                if handle_upstream_event(event_name, data_lines):
                    return
                flush_assistant_audit()
                send_event({"type": "done"})

        def stream_with_runs_api() -> None:
            nonlocal active_run_id
            ensure_session(session_id)
            status, run_payload = request_json(
                f"{get_hermes_base_url()}/runs",
                payload=upstream_payload,
                timeout=30,
            )
            if not (200 <= status < 300):
                raise RuntimeError(f"run submission failed: {run_payload}")
            run_id = str(run_payload.get("run_id") or run_payload.get("id") or "")
            if not run_id:
                raise RuntimeError(
                    f"run submission did not return run_id: {run_payload}"
                )
            active_run_id = run_id
            ACTIVE_RUNS[session_id] = run_id
            send_event(
                {
                    "type": "event",
                    "payload": {"upstream_event": "run.started", **run_payload},
                }
            )
            request = Request(
                f"{get_hermes_base_url()}/runs/{run_id}/events",
                headers={
                    "Accept": "text/event-stream",
                    "Authorization": f"Bearer {get_hermes_api_key()}",
                },
                method="GET",
            )
            stream_sse_response(request)

        def stream_with_chat_completions_api() -> None:
            chat_messages: list[dict[str, object]] = []
            if system_prompt:
                chat_messages.append({"role": "system", "content": system_prompt})
            chat_messages.append({"role": "user", "content": user_message})
            body = json.dumps(
                {
                    "model": DEFAULT_MODEL,
                    "messages": chat_messages,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }
            ).encode("utf-8")
            request = Request(
                f"{get_hermes_base_url()}/chat/completions",
                data=body,
                headers={
                    "Accept": "text/event-stream",
                    "Authorization": f"Bearer {get_hermes_api_key()}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            stream_sse_response(request)

        def stream_with_session_api() -> None:
            ensure_session(session_id)
            body = json.dumps(
                {
                    "input": user_message,
                    **({"instructions": system_prompt} if system_prompt else {}),
                }
            ).encode("utf-8")
            request = Request(
                f"{get_hermes_api_root()}/api/sessions/{session_id}/chat/stream",
                data=body,
                headers={
                    "Accept": "text/event-stream",
                    "Authorization": f"Bearer {get_hermes_api_key()}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            stream_sse_response(request)

        try:
            if use_runs:
                stream_with_runs_api()
            else:
                stream_with_chat_completions_api()
        except HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            try:
                error_payload = json.loads(error_body)
            except json.JSONDecodeError:
                error_payload = {"error": error_body or exc.reason}
            try:
                from ProjectMgr.tool import append_active_project_audit_event

                append_active_project_audit_event(
                    {
                        "event_type": "assistant_error",
                        "summary": "Hermes request failed.",
                        "error": error_payload,
                        "session_id": session_id,
                    }
                )
            except Exception:
                pass
            send_event({"type": "error", "message": error_payload})
        except URLError as exc:
            try:
                from ProjectMgr.tool import append_active_project_audit_event

                append_active_project_audit_event(
                    {
                        "event_type": "assistant_error",
                        "summary": "Hermes request failed.",
                        "error": str(exc.reason),
                        "session_id": session_id,
                    }
                )
            except Exception:
                pass
            send_event({"type": "error", "message": str(exc.reason)})
        except Exception as exc:
            try:
                from ProjectMgr.tool import append_active_project_audit_event

                append_active_project_audit_event(
                    {
                        "event_type": "assistant_error",
                        "summary": "Hermes run failed.",
                        "error": str(exc),
                        "session_id": session_id,
                    }
                )
            except Exception:
                pass
            send_event({"type": "error", "message": str(exc)})
        finally:
            if active_run_id and ACTIVE_RUNS.get(session_id) == active_run_id:
                ACTIVE_RUNS.pop(session_id, None)

    def handle_chat_stop(self) -> None:
        payload = self.read_json()
        session_id = str(payload.get("session_id") or DEFAULT_SESSION_ID)
        STOP_REQUESTED_SESSIONS.add(session_id)
        run_id = str(payload.get("run_id") or ACTIVE_RUNS.get(session_id) or "").strip()
        if not run_id:
            self.send_json(
                {
                    "success": True,
                    "stopped": True,
                    "session_id": session_id,
                    "run_id": None,
                    "message": "Stop requested for session; no active runs API id was available.",
                },
                status=HTTPStatus.OK,
            )
            return
        status, response_payload = request_json(
            f"{get_hermes_base_url()}/runs/{run_id}/stop",
            payload={},
            timeout=10,
        )
        if status in {200, 202, 204, 404}:
            ACTIVE_RUNS.pop(session_id, None)
        self.send_json(
            {
                "success": status in {200, 202, 204, 404},
                "stopped": status in {200, 202, 204, 404},
                "status": status,
                "session_id": session_id,
                "run_id": run_id,
                "response": response_payload,
            },
            status=HTTPStatus.OK,
        )

    def handle_session_list(self) -> None:
        status, response_payload = request_json(
            f"{get_hermes_api_root()}/api/sessions",
            timeout=20,
        )
        self.send_json(response_payload, status=status)

    def handle_session_history(self) -> None:
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        session_id = str((query.get("session_id") or [""])[0]).strip()
        try:
            limit = max(1, min(100, int((query.get("limit") or ["20"])[0])))
        except ValueError:
            limit = 20
        if not session_id:
            self.send_json(
                {"success": False, "error": "session_id is required"},
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        api_root = get_hermes_api_root()
        safe_session_id = quote(session_id, safe="")
        candidates = [
            f"{api_root}/api/sessions/{safe_session_id}/messages?limit={limit}",
            f"{api_root}/api/sessions/{safe_session_id}/history?limit={limit}",
            f"{api_root}/api/sessions/{safe_session_id}?limit={limit}",
        ]
        last_status: int | HTTPStatus = HTTPStatus.NOT_FOUND
        last_payload: dict[str, object] = {
            "error": "No Hermes session history endpoint succeeded"
        }
        for url in candidates:
            status, response_payload = request_json(url, timeout=20)
            if 200 <= int(status) < 300:
                self.send_json(
                    {
                        "success": True,
                        "session_id": session_id,
                        "limit": limit,
                        "source_url": url,
                        "response": response_payload,
                    },
                    status=HTTPStatus.OK,
                )
                return
            last_status = status
            last_payload = response_payload

        self.send_json(
            {
                "success": False,
                "session_id": session_id,
                "status": int(last_status),
                "response": last_payload,
                "error": "Failed to load Hermes session history",
            },
            status=HTTPStatus.OK,
        )

    def handle_session_create(self) -> None:
        payload = self.read_json()
        session_id = str(payload.get("session_id") or "").strip()
        if not session_id:
            session_id = f"vaoforce-web-{int(time.time())}"
        title = str(
            payload.get("title") or f"VAOForce Web Chat {session_id[-8:]}"
        ).strip()
        status, response_payload = request_json(
            f"{get_hermes_api_root()}/api/sessions",
            payload={
                "id": session_id,
                "title": title,
                "model": DEFAULT_MODEL,
            },
            timeout=20,
        )
        success = status in {200, 201, 409}
        self.send_json(
            {
                "success": success,
                "status": status,
                "session_id": session_id,
                "response": response_payload,
            },
            status=HTTPStatus.OK if success else status,
        )

    def handle_session_compress(self) -> None:
        payload = self.read_json()
        session_id = str(payload.get("session_id") or "").strip()
        focus_topic = str(payload.get("focus_topic") or "").strip()
        if not session_id:
            self.send_json(
                {"success": False, "error": "session_id is required"},
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        command = "/compress" + (f" {focus_topic}" if focus_topic else "")
        success, response_payload = run_hermes_slash_command(session_id, command)
        next_session_id = hermes_compression_tip(session_id)
        self.send_json(
            {
                "success": success,
                "session_id": next_session_id,
                "previous_session_id": session_id,
                "response": response_payload,
            },
            status=HTTPStatus.OK if success else HTTPStatus.BAD_GATEWAY,
        )

    def handle_session_reset(self) -> None:
        payload = self.read_json()
        session_id = str(payload.get("session_id") or "").strip()
        if not session_id:
            self.send_json(
                {"success": False, "error": "session_id is required"},
                status=HTTPStatus.BAD_REQUEST,
            )
            return
        status, response_payload = delete_session(session_id)
        self.send_json(
            {
                "success": status in {200, 204, 404},
                "status": status,
                "response": response_payload,
            },
            status=HTTPStatus.OK,
        )

    def read_json(self) -> dict[str, object]:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8") if length else "{}"
        try:
            payload = json.loads(body)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError("JSON body must be an object")
        return payload

    def send_json(
        self, payload: dict[str, object], *, status: int = HTTPStatus.OK
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path: Path) -> None:
        try:
            resolved = path.resolve()
            resolved.relative_to(PUBLIC_DIR.resolve())
            body = resolved.read_bytes()
        except (OSError, ValueError):
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        content_type = (
            mimetypes.guess_type(str(resolved))[0] or "application/octet-stream"
        )
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        print(f"{self.address_string()} - {format % args}")


def main() -> int:
    host = os.getenv("VAOFORCE_CHAT_HOST", DEFAULT_HOST)
    port = int(os.getenv("VAOFORCE_CHAT_PORT", str(DEFAULT_PORT)))
    server = ThreadingHTTPServer((host, port), VAOForceChatHandler)
    print(f"VAOForce Agent Chat listening on http://{host}:{port}")
    print(f"Hermes API: {get_hermes_base_url()}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down VAOForce Agent Chat")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
