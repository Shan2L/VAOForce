# VAOForce Plugin Sources

This directory stores VAOForce-managed Hermes plugin source code:

```text
plugins/
  my-plugin/
    plugin.yaml
    __init__.py
```

Hermes does not scan this directory directly by default. To use one of these
plugins, either copy/install it under `~/.hermes/plugins/`, or move it under
`VAOForce/.hermes/plugins/` and start Hermes from `VAOForce` with:

```bash
HERMES_ENABLE_PROJECT_PLUGINS=true hermes api
```

After installing a plugin into a Hermes-discovered directory, enable it in
`~/.hermes/config.yaml`:

```yaml
plugins:
  enabled:
    - my-plugin
```

For nested plugin types, use the path-derived key shown by `hermes plugins list`,
such as `image_gen/name`, `platforms/name`, or `model-providers/name`.

## dockerOp Usage Flow

When using the `dockerOp` plugin, the agent must not immediately create a
container from hidden assumptions.

Use this flow:

1. Call `get_default_container_params` to get the example/default container
   configuration.
2. Show the full configuration to the user, including:
   - `image_name`
   - `image_tag`
   - `devices`
   - `mounts`
   - `env_vars`
   - `cmd`
   - `entrypoint`
3. When showing `mounts`, point out the recommended workdir mount:

   ```text
   <active ProjectMgr workspace, or ${VAOFORCE_HOME:-$HOME/.vaoforce}> -> /app/VAOForce/workdir
   ```

   Explain that this mount lets commands executed inside the container write
   business output files to `/app/VAOForce/workdir`, while the files persist on
   the host under the current ProjectMgr workspace when a project is active. If
   no project is active, the mount falls back to the default VAOForce workspace.
   Keep this mount unless the user explicitly says they do not need persistent
   container outputs.
4. Ask the user what they want to change, and ask for the final
   `container_name`.
5. Summarize the complete final parameters back to the user.
6. Call `create_docker_container` only after the user explicitly confirms.

The final tool call must include:

```json
{
  "confirmed": true,
  "confirmation_summary": "Full parameter summary confirmed by the user."
}
```

If the user does not explicitly confirm the full configuration, do not create
the container.

## ProjectMgr Usage Flow

`ProjectMgr` owns project lifecycle, project card state, final reports, tool
event audit, and reusable experience. There should be at most one active
project.

Rules:

1. Use the frontend-injected project summary first.
2. Do not call `get_project_progress_card` before every tool. Call it only when
   the user asks about progress/history, before changing project state, or when
   artifact details are missing from the summary.
3. Record `record_project_step` only for phase-level starts, completions,
   blockers, failures, and decisions. Low-level tool calls are automatically
   audited as `tool_events` by the UI.
4. When closing a project, send the returned `markdown_report` to the user.
5. `close_project` consolidates reusable project lessons into ProjectMgr
   experience. Recalled/used experiences should be rated by the user when the UI
   requests feedback.

## vllmBench Usage Flow

The `vllmBench` plugin owns the local vLLM serve + benchmark workflow for an
existing Docker container.

Current tools:

- `get_vllm_bench_example_config`: returns the expected `model_cfg`,
  `serve_cfg`, `profiler_cfg`, and `bench_cfg` JSON shapes.
- `bench_serve_vllm`: starts a separate Python workflow process. That process
  starts vLLM serve, waits for readiness, starts benchmark, and writes progress
  to a `status_file`.
- `poll_vllm_job`: polls either a workflow `status_file` or a container PID/log.
- `convert_bench_log_to_markdown_table`: parses a benchmark log and returns a
  Markdown metrics table.

Treat `bench_serve_vllm` as a background workflow submission tool.

Use this flow:

1. Call `get_vllm_bench_example_config` if the user has not provided exact
   `serve_cfg` and `bench_cfg` objects.
2. Show the full parameters to the user, including `container_name`,
   `model_name`, `model_path`, `log_dir`, `serve_cfg`, and `bench_cfg`.
3. Ask the user what they want to change.
4. Summarize the complete final parameters back to the user.
5. Call `bench_serve_vllm` only after the user explicitly confirms.
6. After the tool returns success, do not wait in the same response for vLLM to
   finish loading or for the benchmark to complete. Immediately tell the user
   the `workflow_id`, `workflow_pid`, `status_file`, and log paths.
7. Use `poll_vllm_job` with the returned `status_file` to report progress.
8. Once benchmark completes, use `convert_bench_log_to_markdown_table` to show
   the benchmark metrics.

For `serve_cfg` and `bench_cfg`, keys must be CLI flags such as `--host`,
`--trust-remote-code`, or `-tp`. Boolean flags use `null`. Numeric values should
be JSON numbers, not strings.

The final tool call must include:

```json
{
  "confirmed": true,
  "confirmation_summary": "Full parameter summary confirmed by the user."
}
```

### vLLM Workflow Return Contract

`bench_serve_vllm` returns:

```json
{
  "success": true,
  "workflow_id": "vllmbench-...",
  "workflow_pid": 12345,
  "container_name": "container",
  "status_file": "/home/user/.vaoforce/logs/vllmBench_workflows/....status.json",
  "serve_log_file": "/app/VAOForce/workdir/VAOFORCE_serve.log",
  "bench_log_file": "/app/VAOForce/workdir/VAOFORCE_bench.log"
}
```

### Chat UI Confirmation Card

The VAOForce chat UI can render an interactive confirmation card. When the agent
needs user approval before running a tool, it should return the full
confirmation information in this fenced block:

````text
```vaoforce-confirmation
{
  "title": "Confirm execution",
  "tool_name": "create_docker_container",
  "summary": "Complete human-readable confirmation summary.",
  "parameters": {
    "container_name": "example",
    "confirmed": true,
    "confirmation_summary": "Same complete summary."
  }
}
```
````

The UI renders the block as a card with `Confirm & Run` and `Cancel` buttons.
When the user clicks `Confirm & Run`, the UI sends a `VAOFORCE_CONFIRM_EXECUTION`
message back to the agent with the full parameter JSON and summary. Only then
should the agent call the tool.

### Removing Containers

For container removal, use `remove_container`.

The agent must:

1. Ask the user for the exact `container_name`.
2. Explain that the container will be removed with `force=True`.
3. Summarize the removal request back to the user.
4. Call `remove_container` only after the user explicitly confirms.

The final remove call must include:

```json
{
  "container_name": "name-confirmed-by-user",
  "confirmed": true,
  "confirmation_summary": "Remove container <name> with force=True, confirmed by the user."
}
```

## tinyUtil vLLM Source Install Flow

`tinyUtil` contains small, confirmed container utility workflows.

Current vLLM source tools:

- `install_vllm_from_source_in_container`
- `poll_vllm_source_install`
- `uninstall_vllm_in_container`
- `poll_vllm_uninstall`

Use this flow:

1. Ask for `container_name` and target `vllm_ref` tag/branch/commit.
2. Use `/app/vllm` as `source_dir`. Do not place vLLM source under
   `/app/VAOForce/workdir`; that mount is for project logs and artifacts.
3. Show the confirmed summary before install/uninstall because the workflow
   modifies the container Python environment and may delete source files.
4. The install workflow runs `python use_existing_torch.py` to preserve the
   container's existing PyTorch, installs local ROCm AMD SMI bindings when found
   under `/opt/rocm/share/amd_smi`, installs build requirements, then runs
   `python setup.py develop`.
5. Poll the returned PID/log file. The tool writes running/completed/blocked
   state to the active project card.
