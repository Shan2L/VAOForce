#!/bin/bash

set -euo pipefail

# install pip dependencies
uv sync

# install hermes agent
if ! command -v hermes &> /dev/null; then
    curl -fsSL https://hermes-agent.nousresearch.com/install.sh | bash -s -- --skip-setup --skip-browser --non-interactive
fi

mkdir -p "$HOME/.vaf"

if ! grep -q "export VAF_HOME=$HOME/.vaf" ~/.bashrc; then
    echo "export VAF_HOME=$HOME/.vaf" >> ~/.bashrc
fi

export VAF_HOME="$HOME/.vaf"

if [[ "${VAF_BOOTSTRAP_HERMES_CONFIG:-1}" == "1" ]]; then
    uv run python scripts/bootstrap_hermes_config.py --force
fi