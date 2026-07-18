import docker
import posixpath
import shlex

DockerClient = None


def get_docker_client() -> docker.DockerClient:
    global DockerClient
    if DockerClient is None:
        DockerClient = docker.from_env()
    return DockerClient


def container_exec_async(container_name: str, command: str, log_file: str) -> int:
    docker_client = get_docker_client()

    try:
        container = docker_client.containers.get(container_name)
    except docker.errors.NotFound:
        raise RuntimeError(f"Container {container_name} not found")

    log_dir = posixpath.dirname(log_file) or "."
    quoted_log_file = shlex.quote(log_file)
    launcher = (
        f"mkdir -p {shlex.quote(log_dir)} && "
        f"bash -lc {shlex.quote(command)} > {quoted_log_file} 2>&1 & echo $!"
    )
    try:
        result = container.exec_run(f"bash -lc {shlex.quote(launcher)}")
    except docker.errors.APIError as e:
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
    except docker.errors.NotFound:
        raise RuntimeError(f"Container {container_name} not found")

    result = container.exec_run(
        f"bash -lc {shlex.quote(f'kill -0 {shlex.quote(str(pid))}')}"
    )
    running = getattr(result, "exit_code", 1) == 0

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
        "log_file": log_file,
        "log_tail": log_tail,
    }
