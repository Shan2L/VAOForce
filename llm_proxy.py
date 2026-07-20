from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from urllib.parse import urlparse

DEFAULT_PUBLIC_MODEL_NAME = "openai/GPT55"
DEFAULT_UPSTREAM_MODEL_NAME = "GPT55"
DEFAULT_BASE_URL = "https://llm-api.amd.com/OpenAI"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 4000
DEFAULT_API_VERSION = "preview"
RUNTIME_CALLBACK_MODULE_NAME = "vaoforce_proxy_gpt55_runtime_callback"
RUNTIME_CALLBACK_INSTANCE_NAME = "gpt55_max_tokens_compat"
RUNTIME_CALLBACK_REF = (
    f"{RUNTIME_CALLBACK_MODULE_NAME}.{RUNTIME_CALLBACK_INSTANCE_NAME}"
)


class ConfigError(ValueError):
    """Raised when the proxy configuration is invalid."""


def validate_base_url(value: str) -> str:
    parsed = urlparse(value)
    if not parsed.scheme or not parsed.netloc:
        raise ConfigError(f"Invalid base URL: {value}")
    return value


def get_runtime_dir() -> Path:
    return Path(
        os.getenv(
            "VAOFORCE_PROXY_RUNTIME_DIR",
            f"{os.getenv('HOME')}/.vaoforce/proxy_runtime",
        )
    )


def env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def build_provider_headers(
    *,
    api_key: str | None,
    api_version: str,
    user: str,
) -> dict[str, str]:
    headers = {
        "api-version": api_version,
        "user": user,
    }
    if api_key:
        headers["Ocp-Apim-Subscription-Key"] = api_key
    return headers


def render_litellm_config(
    *,
    public_model_name: str,
    upstream_model_name: str,
    base_url: str,
    api_key: str | None,
    api_version: str,
    user: str,
    enable_gpt55_compat: bool,
) -> dict[str, object]:
    headers = build_provider_headers(
        api_key=api_key,
        api_version=api_version,
        user=user,
    )
    litellm_params: dict[str, object] = {
        "model": upstream_model_name,
        "api_base": validate_base_url(base_url),
        "custom_llm_provider": "openai",
        "extra_headers": headers,
    }
    if api_key:
        litellm_params["api_key"] = api_key

    return {
        "model_list": [
            {
                "model_name": public_model_name,
                "litellm_params": litellm_params,
                "model_info": {
                    "supports_function_calling": True,
                    "supports_parallel_function_calling": False,
                    "supports_vision": False,
                },
            }
        ],
        "litellm_settings": {
            **({"callbacks": [RUNTIME_CALLBACK_REF]} if enable_gpt55_compat else {}),
            "drop_params": True,
        },
    }


def render_runtime_callback_module(public_model_name: str) -> str:
    return f"""from __future__ import annotations

from copy import deepcopy

from litellm.integrations.custom_logger import CustomLogger


GPT55_PUBLIC_MODEL = "{public_model_name}"


def apply_gpt55_request_compat(data: dict[str, object]) -> dict[str, object]:
    if data.get("model") != GPT55_PUBLIC_MODEL:
        return data

    updated = deepcopy(data)
    if "max_tokens" in updated and "max_completion_tokens" not in updated:
        updated["max_completion_tokens"] = updated.pop("max_tokens")

    # GPT-5.5 only accepts the default temperature. Removing it lets upstream
    # apply its default instead of rejecting Hermes' non-default value.
    if updated.get("temperature") != 1:
        updated.pop("temperature", None)

    return updated


class GPT55RequestCompat(CustomLogger):
    async def async_pre_call_hook(
        self,
        user_api_key_dict,
        cache,
        data: dict[str, object],
        call_type,
    ) -> dict[str, object]:
        return apply_gpt55_request_compat(data)


gpt55_max_tokens_compat = GPT55RequestCompat()
"""


def write_runtime_files(
    *,
    runtime_dir: Path,
    public_model_name: str,
    upstream_model_name: str,
    base_url: str,
    api_key: str | None,
    api_version: str,
    user: str,
    enable_gpt55_compat: bool,
) -> Path:
    runtime_dir.mkdir(parents=True, exist_ok=True)
    config_path = runtime_dir / "litellm-config.json"
    callback_path = runtime_dir / f"{RUNTIME_CALLBACK_MODULE_NAME}.py"

    payload = render_litellm_config(
        public_model_name=public_model_name,
        upstream_model_name=upstream_model_name,
        base_url=base_url,
        api_key=api_key,
        api_version=api_version,
        user=user,
        enable_gpt55_compat=enable_gpt55_compat,
    )
    config_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    callback_path.write_text(
        render_runtime_callback_module(public_model_name), encoding="utf-8"
    )
    return config_path


def build_litellm_env(*, runtime_dir: Path, api_key: str | None) -> dict[str, str]:
    env = dict(os.environ)
    if api_key:
        env.setdefault("OPENAI_API_KEY", api_key)

    existing_pythonpath = env.get("PYTHONPATH")
    runtime_pythonpath = str(runtime_dir)
    env["PYTHONPATH"] = (
        runtime_pythonpath
        if not existing_pythonpath
        else f"{runtime_pythonpath}{os.pathsep}{existing_pythonpath}"
    )
    return env


def start_litellm(
    *,
    runtime_path: Path,
    runtime_dir: Path,
    host: str,
    port: int,
    api_key: str | None,
) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [
            "litellm",
            "--config",
            str(runtime_path),
            "--host",
            host,
            "--port",
            str(port),
        ],
        env=build_litellm_env(runtime_dir=runtime_dir, api_key=api_key),
    )


def main() -> int:
    public_model_name = os.getenv(
        "VAOFORCE_PROXY_PUBLIC_MODEL", DEFAULT_PUBLIC_MODEL_NAME
    )
    upstream_model_name = os.getenv(
        "VAOFORCE_PROXY_UPSTREAM_MODEL", DEFAULT_UPSTREAM_MODEL_NAME
    )
    host = os.getenv("VAOFORCE_PROXY_HOST", DEFAULT_HOST)
    port = int(os.getenv("VAOFORCE_PROXY_PORT", str(DEFAULT_PORT)))
    base_url = os.getenv("VAOFORCE_PROXY_BASE_URL", DEFAULT_BASE_URL)
    api_key = os.getenv("VAOFORCE_API_KEY", None)
    api_version = os.getenv("VAOFORCE_PROXY_API_VERSION", DEFAULT_API_VERSION)
    user = os.getenv("VAOFORCE_PROXY_USER", os.getenv("USER", ""))
    enable_gpt55_compat = env_bool("VAOFORCE_PROXY_ENABLE_GPT55_COMPAT", True)
    runtime_dir = get_runtime_dir()

    if not api_key:
        raise RuntimeError("VAOFORCE_API_KEY is not set")
    if not user:
        raise RuntimeError("VAOFORCE_PROXY_USER is not set")

    try:
        runtime_path = write_runtime_files(
            runtime_dir=runtime_dir,
            public_model_name=public_model_name,
            upstream_model_name=upstream_model_name,
            base_url=base_url,
            api_key=api_key,
            api_version=api_version,
            user=user,
            enable_gpt55_compat=enable_gpt55_compat,
        )
    except (OSError, ConfigError, ValueError) as exc:
        print(f"Configuration error: {exc}")
        return 2

    print(
        f"Starting LiteLLM proxy for {public_model_name} -> {upstream_model_name} "
        f"on {host}:{port}"
    )
    process = start_litellm(
        runtime_path=runtime_path,
        runtime_dir=runtime_dir,
        host=host,
        port=port,
        api_key=api_key,
    )
    return process.wait()


if __name__ == "__main__":
    raise SystemExit(main())
