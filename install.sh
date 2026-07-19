#!/bin/bash

set -euo pipefail

# install pip dependencies
uv sync

# install hermes agent
if ! command -v hermes &> /dev/null; then
    curl -fsSL https://hermes-agent.nousresearch.com/install.sh | bash -s -- --skip-setup --skip-browser --non-interactive
fi

resolve_hermes_python() {
    if [[ -n "${HERMES_PYTHON:-}" ]]; then
        echo "$HERMES_PYTHON"
        return
    fi

    local default_python="$HOME/.hermes/hermes-agent/venv/bin/python"
    if [[ -x "$default_python" ]]; then
        echo "$default_python"
        return
    fi

    local hermes_bin
    hermes_bin="$(command -v hermes)"
    local shebang
    shebang="$(head -n 1 "$hermes_bin" || true)"
    if [[ "$shebang" == '#!'*python* ]]; then
        echo "${shebang#\#!}"
        return
    fi

    local wrapped_hermes
    wrapped_hermes="$(grep -oE '/[^"]+/venv/bin/hermes' "$hermes_bin" | head -n 1 || true)"
    if [[ -n "$wrapped_hermes" ]]; then
        echo "$(dirname "$wrapped_hermes")/python"
        return
    fi

    echo "Unable to resolve Hermes Python. Set HERMES_PYTHON=/path/to/hermes/venv/bin/python." >&2
    return 1
}

# install Hermes plugin runtime dependencies into Hermes' own virtual environment
HERMES_PYTHON_PATH="$(resolve_hermes_python)"
uv pip install docker --python "$HERMES_PYTHON_PATH"

# Optional: install TraceLens into Hermes' Python environment for host-side
# TraceLens analysis orchestration. GPU hardware microbenchmarks should run in
# the target Docker container instead, because they depend on that container's
# ROCm/PyTorch/Triton runtime and GPU visibility.
if [[ "${VAOFORCE_INSTALL_TRACELENS:-0}" == "1" ]]; then
    uv pip install "git+https://github.com/AMD-AGI/TraceLens.git" --python "$HERMES_PYTHON_PATH"
fi

mkdir -p "$HOME/.vaoforce"

if ! grep -q "export VAOFORCE_HOME=$HOME/.vaoforce" ~/.bashrc; then
    echo "export VAOFORCE_HOME=$HOME/.vaoforce" >> ~/.bashrc
fi

export VAOFORCE_HOME="$HOME/.vaoforce"

if [[ "${VAOFORCE_BOOTSTRAP_HERMES_CONFIG:-1}" == "1" ]]; then
    uv run python scripts/bootstrap_hermes_config.py --force
fi

