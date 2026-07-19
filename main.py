from __future__ import annotations

import json
import mimetypes
import os
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

APP_DIR = Path(__file__).resolve().parent
PUBLIC_DIR = APP_DIR / "public"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8787
DEFAULT_HERMES_BASE_URL = "http://127.0.0.1:8642/v1"
DEFAULT_MODEL = "hermes-agent"
DEFAULT_SESSION_ID = "vaoforce-web-chat"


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


def extract_stream_delta(payload: dict[str, object]) -> str:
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

    event_type = payload.get("type") or payload.get("event")
    if event_type in {"response.output_text.delta", "output_text_delta"}:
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
        if self.path == "/api/session/reset":
            self.handle_session_reset()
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
            session_id = ensure_session(
                str(payload.get("session_id") or DEFAULT_SESSION_ID)
            )
        except RuntimeError as exc:
            self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_GATEWAY)
            return

        upstream_payload = {"input": user_message}
        if system_prompt:
            upstream_payload["instructions"] = system_prompt
        body = json.dumps(upstream_payload).encode("utf-8")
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

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        def send_event(event: dict[str, object]) -> None:
            event = dict(event)
            event.setdefault("server_time_ms", int(time.time() * 1000))
            body = f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode("utf-8")
            self.wfile.write(body)
            self.wfile.flush()

        def handle_upstream_event(
            event_name: str | None, data_lines: list[str]
        ) -> bool:
            data = "\n".join(data_lines).strip()
            if not data:
                return False
            if data == "[DONE]":
                send_event({"type": "done"})
                return True
            try:
                event_payload = json.loads(data)
            except json.JSONDecodeError:
                send_event({"type": "raw", "content": data})
                return False

            if (
                event_name
                and isinstance(event_payload, dict)
                and "upstream_event" not in event_payload
            ):
                event_payload["upstream_event"] = event_name

            if event_name == "assistant.delta":
                delta = event_payload.get("delta")
                if isinstance(delta, str):
                    send_event({"type": "delta", "content": delta})
                    return False

            if event_name in {
                "tool.started",
                "tool.completed",
                "tool.failed",
                "tool.progress",
                "run.started",
                "run.completed",
                "assistant.completed",
                "message.started",
            }:
                send_event({"type": "event", "payload": event_payload})
                return False

            delta = extract_stream_delta(event_payload)
            if delta:
                send_event({"type": "delta", "content": delta})
            else:
                send_event({"type": "event", "payload": event_payload})
            return False

        try:
            with urlopen(request, timeout=180) as response:
                event_name: str | None = None
                data_lines: list[str] = []
                for raw_line in response:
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
                send_event({"type": "done"})
        except HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            try:
                error_payload = json.loads(error_body)
            except json.JSONDecodeError:
                error_payload = {"error": error_body or exc.reason}
            send_event({"type": "error", "message": error_payload})
        except URLError as exc:
            send_event({"type": "error", "message": str(exc.reason)})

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
