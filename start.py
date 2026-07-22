import os

import signal
import socket
import subprocess
import time
from datetime import datetime

processes = []
log_files = []
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

VAOFORCE_HOME = os.getenv("VAOFORCE_HOME") or os.path.join(
    os.path.expanduser("~"), ".vaoforce"
)
VAOFORCE_LOG_DIR = os.path.join(VAOFORCE_HOME, "logs")

datetime_str = datetime.now().strftime("%Y%m%d_%H%M%S")
CUR_LOG_DIR = os.path.join(VAOFORCE_LOG_DIR, f"vaoforce_{datetime_str}")


PROXY_LOG_FILE = os.path.join(CUR_LOG_DIR, "proxy.log")
HERMES_LOG_FILE = os.path.join(CUR_LOG_DIR, "hermes.log")
SERVER_LOG_FILE = os.path.join(CUR_LOG_DIR, "server.log")

LOG_TAIL_INTERVAL_SECONDS = 1
MAX_LOG_LINES_PER_TICK = 120


REQUIRED_PORTS = {
    "LiteLLM proxy": int(os.getenv("VAOFORCE_PROXY_PORT", "4000")),
    "Hermes API": int(os.getenv("API_SERVER_PORT", "8642")),
    "VAOForce chat server": int(os.getenv("VAOFORCE_CHAT_PORT", "8787")),
}


def port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def check_required_ports():
    occupied = [
        (name, port) for name, port in REQUIRED_PORTS.items() if port_in_use(port)
    ]
    if occupied:
        details = ", ".join(f"{name}:{port}" for name, port in occupied)
        raise RuntimeError(
            f"Required port(s) already in use: {details}. "
            "Stop the old VAOForce/Hermes processes before starting again."
        )


def vaoforce_timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def vaoforce_log(message: str):
    print(f"[VAOForce][{vaoforce_timestamp()}] {message}", flush=True)


class LogFollower:
    def __init__(self, label: str, path: str):
        self.label = label
        self.path = path
        self.offset = 0
        self.partial = ""

    def emit_new_lines(self):
        if not os.path.exists(self.path):
            return

        size = os.path.getsize(self.path)
        if size < self.offset:
            self.offset = 0
            self.partial = ""
        if size == self.offset:
            return

        with open(self.path, "r", encoding="utf-8", errors="replace") as handle:
            handle.seek(self.offset)
            chunk = handle.read()
            self.offset = handle.tell()

        if not chunk:
            return

        text = self.partial + chunk
        if text.endswith("\n"):
            lines = text.splitlines()
            self.partial = ""
        else:
            lines = text.splitlines()
            self.partial = lines.pop() if lines else text

        if len(lines) > MAX_LOG_LINES_PER_TICK:
            omitted = len(lines) - MAX_LOG_LINES_PER_TICK
            lines = lines[-MAX_LOG_LINES_PER_TICK:]
            print(
                f"[{self.label}] ... omitted {omitted} earlier log lines ...",
                flush=True,
            )

        for line in lines:
            print(f"[{self.label}] {line}", flush=True)


def start_process(cmd, log_file, env_overrides=None):
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    if env_overrides:
        env.update(env_overrides)

    log_handle = open(log_file, "a", buffering=1)
    log_files.append(log_handle)

    proc = subprocess.Popen(
        cmd,
        cwd=SCRIPT_DIR,
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    return proc


def terminate_process_tree(proc, label):
    if proc.poll() is not None:
        return
    vaoforce_log(f"Stopping {label}...")
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=8)
        return
    except ProcessLookupError:
        return
    except Exception:
        pass

    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=3)
    except ProcessLookupError:
        return
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def main():
    if not os.path.exists(CUR_LOG_DIR):
        os.makedirs(CUR_LOG_DIR)
    try:
        check_required_ports()
        # 1. start proxy process
        vaoforce_log("Starting proxy process...")
        api_key = os.getenv("VAOFORCE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "VAOFORCE_API_KEY is not set. Start with: "
                "VAOFORCE_API_KEY=<key> uv run python start.py"
            )
        proxy_env = {"VAOFORCE_API_KEY": api_key}
        proxy_proc = start_process(
            ["python3", "-u", "llm_proxy.py"], PROXY_LOG_FILE, env_overrides=proxy_env
        )
        processes.append(proxy_proc)
        vaoforce_log(f"Proxy process started. Log: {PROXY_LOG_FILE}")

        # 2. start hermes process
        vaoforce_log("Starting hermes process...")
        hermes_env = {
            "HERMES_ENABLE_PROJECT_PLUGINS": os.getenv(
                "HERMES_ENABLE_PROJECT_PLUGINS",
                "true",
            )
        }
        hermes_proc = start_process(
            ["hermes", "gateway"], HERMES_LOG_FILE, env_overrides=hermes_env
        )
        processes.append(hermes_proc)
        vaoforce_log(f"Hermes process started. Log: {HERMES_LOG_FILE}")
        # 3. start server process
        vaoforce_log("Starting server.py process...")
        server_proc = start_process(
            ["python3", "-u", "main.py"],
            SERVER_LOG_FILE,
        )
        processes.append(server_proc)
        vaoforce_log(f"server.py process started. Log: {SERVER_LOG_FILE}")
        log_followers = [
            LogFollower("proxy", PROXY_LOG_FILE),
            LogFollower("hermes", HERMES_LOG_FILE),
            LogFollower("server.py", SERVER_LOG_FILE),
        ]
        # wait for any child process to exit
        exit_codes = [None] * len(processes)
        while True:
            for follower in log_followers:
                follower.emit_new_lines()

            for idx, proc in enumerate(processes):
                ret = proc.poll()
                if ret is not None:
                    for follower in log_followers:
                        follower.emit_new_lines()
                    exit_codes[idx] = ret
                    raise RuntimeError(
                        f"Process {idx} ({proc.args}) exited with code {ret}"
                    )
            time.sleep(LOG_TAIL_INTERVAL_SECONDS)

    except (KeyboardInterrupt, RuntimeError) as e:
        vaoforce_log(f"Exiting: {e}")
    finally:
        # clean up all service processes
        for idx, proc in reversed(list(enumerate(processes))):
            terminate_process_tree(proc, f"process {idx} ({proc.args})")

        for log_file in log_files:
            log_file.close()


if __name__ == "__main__":
    if not os.getenv("VAOFORCE_HOME"):
        raise RuntimeError("VAOFORCE_HOME is not set, install VAOForce first")
    main()
