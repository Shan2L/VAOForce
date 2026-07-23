# VAOForce

VAOForce is a local Hermes-backed agent chat UI with VAOForce-specific project
management, Docker, vLLM, profiling, TraceLens, source-analysis, and kernel-lab
plugins.

## Install

```bash
bash install.sh
```

The installer writes a VAOForce-ready Hermes config to `~/.hermes/config.yaml`
and a VAOForce Hermes identity prompt to `~/.hermes/SOUL.md`, so the Hermes setup
wizard can be skipped. Existing files are backed up as
`config.yaml.vaoforce-backup-<timestamp>` and `SOUL.md.vaoforce-backup-<timestamp>`.

When Hermes is not installed yet, `install.sh` installs it with
`--skip-setup --skip-browser --non-interactive`, then writes the VAOForce config
and soul directly. This avoids the slow Chromium/Playwright setup path and skips
prompts for optional system build tools on machines without sudo.

VAOForce plugin runtime dependencies are installed into Hermes' own virtual
environment. If the Hermes Python cannot be auto-detected, set:

```bash
HERMES_PYTHON=/path/to/hermes/venv/bin/python bash install.sh
```

To install dependencies without changing Hermes config:

```bash
VAOFORCE_BOOTSTRAP_HERMES_CONFIG=0 bash install.sh
```

To rewrite Hermes config but keep an existing `~/.hermes/SOUL.md` unchanged:

```bash
uv run python scripts/bootstrap_hermes_config.py --force --skip-soul
```

To also install TraceLens into Hermes' virtual environment for `analysis.md`
generation:

```bash
VAOFORCE_INSTALL_TRACELENS=1 bash install.sh
```

## Run

Start VAOForce from this repository root:

```bash
VAOFORCE_API_KEY=<key> uv run python start.py
```

Then open:

```text
http://127.0.0.1:8787
```

`start.py` launches three local processes and streams their logs:

- LiteLLM proxy on `127.0.0.1:4000`
- Hermes gateway on `127.0.0.1:8642`
- VAOForce chat server on `127.0.0.1:8787`

If one of those ports is already in use, stop the old VAOForce instance before
starting again.

## Model Configuration

By default, the local proxy exposes `openai/GPT55` to Hermes and forwards to the
upstream deployment `GPT55`.

The recommended way to change models is to keep the public model name stable and
only change the proxy's upstream target. This avoids rewriting
`~/.hermes/config.yaml`; Hermes continues to call `openai/GPT55`, and the local
LiteLLM proxy decides which AMD LLM API deployment receives the request.

### Keep Hermes Config Unchanged

Use this when you only want to change the backend model:

```bash
VAOFORCE_API_KEY=<key> \
VAOFORCE_PROXY_PUBLIC_MODEL=openai/GPT55 \
VAOFORCE_PROXY_UPSTREAM_MODEL=<upstream-deployment-name> \
VAOFORCE_PROXY_BASE_URL=https://llm-api.amd.com/OpenAI \
VAOFORCE_PROXY_ENABLE_GPT55_COMPAT=false \
uv run python start.py
```

For GPT-5.6 Sol, use:

```bash
VAOFORCE_API_KEY=<key> \
VAOFORCE_PROXY_PUBLIC_MODEL=openai/GPT55 \
VAOFORCE_PROXY_UPSTREAM_MODEL=gpt-5.6-sol \
VAOFORCE_PROXY_BASE_URL=https://llm-api.amd.com/OpenAI \
VAOFORCE_PROXY_ENABLE_GPT55_COMPAT=true \
uv run python start.py
```

`VAOFORCE_PROXY_ENABLE_GPT55_COMPAT=true` strips unsupported non-default
temperature values and maps `max_tokens` to `max_completion_tokens` for GPT-5.x
style deployments. Disable it for non-GPT-5-compatible backends.

For OnPrem `GPT-oss-20B`, use:

```bash
VAOFORCE_API_KEY=<key> \
VAOFORCE_PROXY_PUBLIC_MODEL=openai/GPT55 \
VAOFORCE_PROXY_UPSTREAM_MODEL=GPT-oss-20B \
VAOFORCE_PROXY_BASE_URL=https://llm-api.amd.com/OnPrem \
VAOFORCE_PROXY_ENABLE_GPT55_COMPAT=false \
uv run python start.py
```

### Change The Public Model Name

Only do this if you also want Hermes to send a different model name to the local
proxy. The public model name in Hermes config and the proxy must match.

```bash
export VAOFORCE_PROXY_PUBLIC_MODEL="openai/MyModel"
uv run python scripts/bootstrap_hermes_config.py --force

VAOFORCE_API_KEY=<key> \
VAOFORCE_PROXY_PUBLIC_MODEL="openai/MyModel" \
VAOFORCE_PROXY_UPSTREAM_MODEL="MyModel" \
VAOFORCE_PROXY_ENABLE_GPT55_COMPAT=false \
uv run python start.py
```

### Discover AMD Deployments

The AMD API Gateway exposes discovery endpoints that can be queried with the
same subscription key used by `VAOFORCE_API_KEY`:

```text
GET https://llm-api.amd.com/models
GET https://llm-api.amd.com/api/Home/AvailableDeployment/<model>
GET https://llm-api.amd.com/api/Home/Deployment/<deployment_id>
GET https://llm-api.amd.com/api/HealthStatus/Models
```

For direct smoke testing without changing VAOForce, use:

```bash
AMD_LLM_SUBSCRIPTION_KEY=<key> \
python3 scripts/amd_llm_probe.py --model gpt-5.6-sol
```

The Azure-style deployment path also works when you already know the deployment
id:

```bash
AMD_LLM_SUBSCRIPTION_KEY=<key> \
python3 scripts/amd_llm_probe.py \
  --mode azure \
  --deployment-id dvue-aoai-001-gpt-5.6-sol \
  --model default
```

Claude models require a Claude-capable deployment and subscription access. The
OpenAI-compatible `/OpenAI/chat/completions` route is not enough if the gateway
does not expose the requested Claude model for the current key.

For OnPrem endpoint smoke testing:

```bash
export VAOFORCE_API_KEY=<key>
export VAOFORCE_PROXY_BASE_URL="https://llm-api.amd.com/OnPrem"
export VAOFORCE_PROXY_UPSTREAM_MODEL="GPT-oss-20B"
uv run python scripts/test_onprem_model.py
```

## Project Workflow

`ProjectMgr` keeps one active project at a time. Project records live under
`${VAOFORCE_HOME:-$HOME/.vaoforce}/projects/workspaces/<uuid>/`, while the
ProjectMgr experience database lives with the plugin source:

```text
.hermes/plugins/ProjectMgr/data/project_manager_experience.json
```

When a project is active, VAOForce tools default their host outputs into that
project workspace. Docker containers should keep this mount:

```text
<active project workspace> -> /app/VAOForce/workdir
```

Use the project card in the UI to inspect progress, send ProjectMgr notes, and
close the project. Closing a project writes `project_report.md`, returns the
Markdown report to the chat, and consolidates reusable lessons into ProjectMgr
experience.

## Key Plugins

- `ProjectMgr`: project lifecycle, progress, reports, tool-event audit, and
  reusable experience recall/rating.
- `dockerOp`: confirmed Docker container creation/removal with project workspace
  mounts.
- `vllmBench` / `vllmSweep` / `torchProf`: vLLM serve, benchmark, parameter
  sweeps, torch profiling workflows, polling, reports, and serve cleanup
  confirmations.
- `traceLens`: TraceLens analysis, trace merge, hardware baseline, perf and
  collective reports.
- `commLab`: multi-rank communication analysis, torch.distributed/RCCL
  collective benchmarks, hardware baselines, and collective replay workspaces.
- `codeScope`: source analysis, vLLM operator/kernel indexing, runtime signature
  capture.
- `kernelLab`: isolated kernel workspace generation for correctness and
  benchmark experiments.
- `tinyUtil`: small container utilities, including vLLM source install/uninstall.
- `systemSpy`: lightweight host/container status checks.
- `isaEncyclopedia` / `rocProf`: ISA lookup and ROCprof workflows for deeper GPU
  analysis.

## Build or Remove vLLM In An Existing Container

Use `tinyUtil.install_vllm_from_source_in_container` to build vLLM from source in
an existing ROCm/PyTorch container. The default source checkout is `/app/vllm`;
do not put vLLM source under `/app/VAOForce/workdir`, which is reserved for
project logs and artifacts.

The tool does the following:

- clone/update vLLM
- checkout the requested tag/branch/commit
- run `python use_existing_torch.py`
- install local ROCm AMD SMI Python bindings if available
- install build/ROCm requirements
- run `python setup.py develop`

Use `tinyUtil.uninstall_vllm_in_container` to run `pip uninstall -y vllm` and
optionally remove `/app/vllm`.

Both workflows are asynchronous and can be polled with their corresponding
`poll_*` tools. They also update the active project card.
