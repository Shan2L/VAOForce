from docker.types import Ulimit
import docker
import copy
import json
import os
from vaoforce_common import CONTAINER_WORKDIR, default_workdir_mount


def ensure_default_workdir_mount(mounts: list[dict]) -> None:
    current_mount = default_workdir_mount()
    for mount in mounts:
        if mount.get("target") == CONTAINER_WORKDIR:
            os.makedirs(mount["source"], exist_ok=True)
            return
    os.makedirs(current_mount["source"], exist_ok=True)
    mounts.append(current_mount)


BASE_CONTAINER_PARAMS = {
    "image_name": "mkmhub.amd.com/sw-cserocmopt-dev/release/wuxi_w7800/vllm0.16.0_pytorch2.9.1_rocm7.2",
    "image_tag": "20260311",
    "devices": [
        "/dev/dri/renderD134",
        "/dev/dri/renderD135",
    ],
    "mounts": [
        {
            "source": "/home/DomainUsers/syliu",
            "target": "/home/sylvan",
        },
        {
            "source": "/home/nfs_share/huggingface/",
            "target": "/home/nfs_share/huggingface/",
        },
    ],
    "env_vars": {
        "VLLM_USE_TRITON_FLASH_ATTN": "1",
        "PYTORCH_TUNABLEOP_ENABLED": "0",
        "PYTORCH_TUNABLEOP_TUNING": "0",
        "PYTORCH_TUNABLEOP_VERBOSE": "0",
        "PYTHONPATH": "/opt/rocm/lib",
        "NCCL_P2P_DISABLE": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_MLA_DISABLE": "1",
        "NCCL_DEBUG": "VERSION",
    },
    "cmd": None,
    "entrypoint": None,
}


def default_container_params() -> dict:
    params = copy.deepcopy(BASE_CONTAINER_PARAMS)
    params["mounts"].append(default_workdir_mount())
    return params


class CreateDockerContainerConfig:

    def __init__(
        self,
        image_name: str,
        image_tag: str,
        devices: list[str],
        mounts: list[dict],
        env_vars: dict,
        container_name: str,
        cmd: list[str] | None = None,
        entrypoint: list[str] | None = None,
    ):
        self.image_name = image_name
        self.image_tag = image_tag
        self.devices = devices or []
        self.mounts = mounts or []
        self.env_vars = env_vars or {}
        self.container_name = container_name
        self.cmd = cmd or []
        self.entrypoint = entrypoint or []

    @property
    def full_image_name(self):
        return f"{self.image_name}:{self.image_tag}"

    @property
    def build_mounts(self):
        ensure_default_workdir_mount(self.mounts)
        return [
            docker.types.Mount(
                target=mount["target"],
                source=mount["source"],
                type="bind",
            )
            for mount in self.mounts
        ]


DOCKER_CLIENT = None


def get_docker_client():
    global DOCKER_CLIENT
    if DOCKER_CLIENT is None:
        DOCKER_CLIENT = docker.from_env()
    return DOCKER_CLIENT


def create_docker_container(
    image_name: str,
    image_tag: str,
    devices: list[str],
    mounts: list[dict],
    env_vars: dict,
    container_name: str,
    cmd: list[str] | None = None,
    entrypoint: list[str] | None = None,
):
    config = CreateDockerContainerConfig(
        image_name,
        image_tag,
        devices,
        mounts,
        env_vars,
        container_name,
        cmd,
        entrypoint,
    )

    rocm_devices = [
        "/dev/kfd",
        "/dev/mem",
    ]
    devices = list(dict.fromkeys(rocm_devices + (config.devices or ["/dev/dri/"])))

    docker_client = get_docker_client()
    container = docker_client.containers.run(
        image=config.full_image_name,
        name=config.container_name,
        pid_mode="host",
        ipc_mode="host",
        network_mode="host",
        cap_add=["SYS_ADMIN", "SYS_PTRACE"],
        devices=devices,
        ulimits=[
            Ulimit(name="memlock", soft=-1, hard=-1),
            Ulimit(name="nofile", soft=65535, hard=65535),
        ],
        shm_size="128G",
        group_add=["video"],
        security_opt=["seccomp=unconfined"],
        mounts=config.build_mounts,
        environment=config.env_vars,
        entrypoint=config.entrypoint or None,
        command=config.cmd or None,
        tty=True,
        stdin_open=True,
        detach=True,
        remove=False,
    )

    return container


def get_workdir_mount_mapping(container):
    container.reload()
    for mount in container.attrs.get("Mounts", []):
        if mount.get("Destination") == CONTAINER_WORKDIR:
            return {
                "source": mount.get("Source"),
                "target": mount.get("Destination"),
                "type": mount.get("Type"),
                "mode": mount.get("Mode"),
                "rw": mount.get("RW"),
            }
    return None


def create_docker_container_tool(params, **kwargs):
    del kwargs

    if params.get("confirmed") is not True:
        return json.dumps(
            {
                "success": False,
                "error": (
                    "Refusing to create container before explicit user confirmation. "
                    "Ask the user to confirm the complete parameter summary first."
                ),
            }
        )

    if not params.get("confirmation_summary"):
        return json.dumps(
            {
                "success": False,
                "error": "Missing confirmation_summary for the confirmed parameters.",
            }
        )

    try:
        container = create_docker_container(
            image_name=params["image_name"],
            image_tag=params["image_tag"],
            devices=params.get("devices", []),
            mounts=params.get("mounts", []),
            env_vars=params.get("env_vars", {}),
            container_name=params["container_name"],
            cmd=params.get("cmd"),
            entrypoint=params.get("entrypoint"),
        )
    except KeyError as exc:
        return json.dumps(
            {"success": False, "error": f"Missing required parameter: {exc.args[0]}"}
        )
    except docker.errors.DockerException as exc:
        return json.dumps({"success": False, "error": str(exc)})

    workdir_mount = get_workdir_mount_mapping(container)
    result = {
        "success": True,
        "container": {
            "id": container.short_id,
            "name": container.name,
            "status": container.status,
            "image": params["image_name"] + ":" + params["image_tag"],
        },
    }

    if workdir_mount:
        result["workdir_mount"] = workdir_mount
    else:
        recommended_mount = default_workdir_mount()
        result["warnings"] = [
            (
                f"No mount found for {CONTAINER_WORKDIR}. Business outputs "
                "written inside the container may not persist to the host. "
                f"Recommended mount: {recommended_mount['source']} -> {recommended_mount['target']}."
            )
        ]

    return json.dumps(result)


def get_default_container_params_tool(params, **kwargs):
    del params, kwargs
    defaults = default_container_params()
    workdir_mount = defaults["mounts"][-1]
    return json.dumps(
        {
            "success": True,
            "defaults": defaults,
            "instructions": (
                "Show these defaults to the user, ask for the container_name, "
                "ask whether any default should be changed, then summarize the "
                "complete final parameters and wait for explicit confirmation "
                "before calling create_docker_container. Explain that the "
                f"{workdir_mount['source']} -> {workdir_mount['target']} mount "
                "should normally be kept so commands run inside the container can "
                "persist business output files back to the host. This workdir is "
                "the active ProjectMgr workspace when a project is active; otherwise "
                "it falls back to VAOForce's default workspace."
            ),
        }
    )


def remove_container_tool(params, **kwargs):
    del kwargs

    if params.get("confirmed") is not True:
        return json.dumps(
            {
                "success": False,
                "error": "Refusing to remove container before explicit user confirmation. "
                "Ask the user to confirm the complete parameter summary first.",
            }
        )

    if not params.get("confirmation_summary"):
        return json.dumps(
            {
                "success": False,
                "error": "Missing confirmation_summary for the confirmed removal.",
            }
        )

    try:
        container_name = params["container_name"]
        docker_client = get_docker_client()
        docker_client.containers.get(container_name).remove(force=True)
    except docker.errors.DockerException as exc:
        return json.dumps({"success": False, "error": str(exc)})

    return json.dumps({"success": True, "removed_container": params["container_name"]})
