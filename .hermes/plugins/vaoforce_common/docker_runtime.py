import os
import posixpath
import shlex

DockerClient = None
DockerClientPid = None
DockerModule = None


def get_docker_module():
    global DockerModule
    if DockerModule is None:
        try:
            import docker
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Docker Python SDK is not installed in the Hermes runtime. "
                "Run install.sh or install it with: uv pip install docker --python <hermes-python>."
            ) from exc
        DockerModule = docker
    return DockerModule


def get_docker_client():
    global DockerClient, DockerClientPid
    current_pid = os.getpid()
    if DockerClient is None or DockerClientPid != current_pid:
        if DockerClient is not None:
            try:
                DockerClient.close()
            except Exception:
                pass
        docker = get_docker_module()
        DockerClient = docker.from_env()
        DockerClientPid = current_pid
    return DockerClient


def container_exec_async(container_name: str, command: str, log_file: str) -> int:
    docker_client = get_docker_client()

    try:
        container = docker_client.containers.get(container_name)
    except get_docker_module().errors.NotFound:
        raise RuntimeError(f"Container {container_name} not found")

    log_dir = posixpath.dirname(log_file) or "."
    quoted_log_file = shlex.quote(log_file)
    launcher = (
        f"mkdir -p {shlex.quote(log_dir)} && "
        f"bash -lc {shlex.quote(command)} > {quoted_log_file} 2>&1 & echo $!"
    )
    try:
        result = container.exec_run(f"bash -lc {shlex.quote(launcher)}")
    except get_docker_module().errors.APIError as e:
        raise RuntimeError(
            f"Failed to execute command {command} in container {container_name}: {e}"
        ) from e

    exit_code = getattr(result, "exit_code", 0)
    output = getattr(result, "output", b"")
    text = output.decode("utf-8", errors="replace").strip()
    if exit_code != 0:
        raise RuntimeError(
            f"Failed to execute command {command} in container {container_name}: {text}"
        )

    pid = text.splitlines()[-1].strip() if text else ""
    if not pid:
        raise RuntimeError(f"Command started without returning a PID: {command}")
    return int(pid)


def container_pid_status(
    container_name: str,
    pid: int | str,
    log_file: str | None = None,
    tail_lines: int = 40,
) -> dict:
    docker_client = get_docker_client()
    try:
        container = docker_client.containers.get(container_name)
    except get_docker_module().errors.NotFound:
        raise RuntimeError(f"Container {container_name} not found")

    result = container.exec_run(
        f"bash -lc {shlex.quote(f'kill -0 {shlex.quote(str(pid))}')}"
    )
    running = getattr(result, "exit_code", 1) == 0
    descendants = []
    if running:
        tree_script = (
            "collect_tree() { "
            'local current="$1"; '
            'for child in $(pgrep -P "$current" 2>/dev/null || true); do '
            'echo "$child"; collect_tree "$child"; '
            "done; "
            "}; "
            f"collect_tree {shlex.quote(str(pid))}"
        )
        tree_result = container.exec_run(f"bash -lc {shlex.quote(tree_script)}")
        tree_output = getattr(tree_result, "output", b"").decode(
            "utf-8", errors="replace"
        )
        descendants = [
            int(line.strip())
            for line in tree_output.splitlines()
            if line.strip().isdigit()
        ]

    log_tail = ""
    if log_file:
        safe_log_file = shlex.quote(log_file)
        tail_cmd = f"if [ -f {safe_log_file} ]; then tail -n {int(tail_lines)} {safe_log_file}; fi"
        tail_result = container.exec_run(f"bash -lc {shlex.quote(tail_cmd)}")
        output = getattr(tail_result, "output", b"")
        log_tail = output.decode("utf-8", errors="replace")

    return {
        "container_name": container_name,
        "pid": int(pid),
        "running": running,
        "completed": not running,
        "descendant_pids": descendants,
        "log_file": log_file,
        "log_tail": log_tail,
    }


def container_terminate_pid(
    container_name: str, pid: int | str, timeout_seconds: int = 8
) -> dict:
    docker_client = get_docker_client()
    try:
        container = docker_client.containers.get(container_name)
    except get_docker_module().errors.NotFound:
        raise RuntimeError(f"Container {container_name} not found")

    root_pid = int(pid)
    safe_pid = shlex.quote(str(root_pid))
    safe_timeout = max(1, int(timeout_seconds))
    script = f"""
set -u
root={safe_pid}
timeout={safe_timeout}

collect_tree() {{
  local current="$1"
  echo "$current"
  for child in $(pgrep -P "$current" 2>/dev/null || true); do
    collect_tree "$child"
  done
}}

if ! kill -0 "$root" 2>/dev/null; then
  echo "status=already_stopped"
  echo "root=$root"
  echo "pids="
  exit 0
fi

pids=$(collect_tree "$root" | awk '!seen[$0]++')
echo "root=$root"
echo "pids=$(echo "$pids" | paste -sd, -)"

# Gracefully stop children before parents so vLLM workers do not survive the launcher.
for target in $(echo "$pids" | tac); do
  kill -TERM "$target" 2>/dev/null || true
done

for _ in $(seq 1 "$timeout"); do
  still_running=""
  for target in $pids; do
    if kill -0 "$target" 2>/dev/null; then
      still_running="$still_running $target"
    fi
  done
  if [ -z "$still_running" ]; then
    echo "status=stopped"
    exit 0
  fi
  sleep 1
done

for target in $(echo "$pids" | tac); do
  kill -KILL "$target" 2>/dev/null || true
done
echo "status=killed"
"""
    command = f"bash -lc {shlex.quote(script)}"
    result = container.exec_run(f"bash -lc {shlex.quote(command)}")
    output = getattr(result, "output", b"").decode("utf-8", errors="replace").strip()
    exit_code = getattr(result, "exit_code", 1)
    if exit_code != 0:
        raise RuntimeError(
            f"Failed to terminate PID {pid} in container {container_name}: {output}"
        )
    lines = output.splitlines()
    status = "unknown"
    terminated_pids = []
    for line in lines:
        if line.startswith("status="):
            status = line.split("=", 1)[1]
        elif line.startswith("pids="):
            terminated_pids = [
                int(value)
                for value in line.split("=", 1)[1].split(",")
                if value.strip().isdigit()
            ]
    return {
        "container_name": container_name,
        "pid": root_pid,
        "terminated_pids": terminated_pids,
        "termination_status": status,
        "raw_output": output,
    }
