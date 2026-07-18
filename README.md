# VAF

VAF is a local Hermes-backed agent chat UI with VAF-specific Docker and vLLM
plugins.

## Install

```bash
bash install.sh
```

The installer writes a VAF-ready Hermes config to `~/.hermes/config.yaml` so the
Hermes setup wizard can be skipped. If a config already exists, it is backed up
as `config.yaml.vaf-backup-<timestamp>`.

When Hermes is not installed yet, `install.sh` installs it with
`--skip-setup --skip-browser --non-interactive`, then writes the VAF config
directly. This avoids the slow Chromium/Playwright setup path and skips prompts
for optional system build tools on machines without sudo.

VAF plugin runtime dependencies are installed into Hermes' own virtual
environment. If the Hermes Python cannot be auto-detected, set:

```bash
HERMES_PYTHON=/path/to/hermes/venv/bin/python bash install.sh
```

To install dependencies without changing Hermes config:

```bash
VAF_BOOTSTRAP_HERMES_CONFIG=0 bash install.sh
```

## Run

Start VAF from this repository root:

```bash
VAF_API_KEY=<key> uv run python start.py
```

Then open:

```text
http://127.0.0.1:8787
```
