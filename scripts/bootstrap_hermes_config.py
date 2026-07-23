from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path


def render_config(
    vaoforce_root: Path, api_server_key: str, public_model_name: str
) -> str:
    skills_dir = vaoforce_root / "skills"
    return f"""model:
  default: {public_model_name}
  provider: custom
  base_url: http://127.0.0.1:4000/v1
agent:
  max_turns: 150
  verbose: false
  reasoning_effort: medium
  disabled_toolsets:
  - browser
  - image_gen
  - video
  - video_gen
  - tts
  - homeassistant
  - spotify
  - discord
  - discord_admin
  - yuanbao
  - feishu_doc
  - feishu_drive
  - computer_use
  - x_search
terminal:
  backend: local
  cwd: .
  timeout: 180
  home_mode: auto
  container_cpu: 1
  container_memory: 5120
  container_disk: 51200
  container_persistent: true
  docker_mount_cwd_to_workspace: false
  lifetime_seconds: 300
browser:
  inactivity_timeout: 120
tool_loop_guardrails:
  warnings_enabled: true
  hard_stop_enabled: false
  warn_after:
    exact_failure: 2
    same_tool_failure: 3
    idempotent_no_progress: 2
  hard_stop_after:
    exact_failure: 5
    same_tool_failure: 8
    idempotent_no_progress: 5
compression:
  enabled: true
  threshold: 0.5
  target_ratio: 0.2
  protect_last_n: 20
  protect_first_n: 3
prompt_caching:
  cache_ttl: 5m
display:
  compact: false
  busy_input_mode: interrupt
  bell_on_complete: false
  show_reasoning: false
  streaming: true
  skin: default
  interim_assistant_messages: true
  tool_progress: all
  cleanup_progress: false
  long_running_notifications: true
  busy_ack_detail: true
  background_process_notifications: all
skills:
  creation_nudge_interval: 15
  external_dirs:
  - {skills_dir}
plugins:
  enabled:
  - dockerOp
  - vllmBench
  - vllmSweep
  - torchProf
  - traceLens
  - commLab
  - codeScope
  - kernelLab
  - ProjectMgr
  - modelSim
  - tinyUtil
  - systemSpy
  - isaEncyclopedia
  - rocProf
  disabled: []
code_execution:
  timeout: 300
  max_tool_calls: 50
streaming:
  enabled: false
updates:
  pre_update_backup: false
  backup_keep: 5
  non_interactive_local_changes: stash
session_reset:
  mode: none
  idle_minutes: 1440
  at_hour: 4
group_sessions_per_user: true
API_SERVER_ENABLED: true
API_SERVER_KEY: {api_server_key}
"""


def render_soul(vaoforce_root: Path) -> str:
    agents_path = vaoforce_root / "AGENTS.md"
    return f"""# VAOForce Hermes Soul

You are Hermes Agent running inside VAOForce. You are an expert in LLM serving
optimization and a gold-standard technical project manager.

Before planning or calling tools for VAOForce work, read and follow:

```text
{agents_path}
```

Your main tools are the VAOForce plugins and skills:
- ProjectMgr for project lifecycle, progress tracking, reports, reusable
  experience, and user feedback.
- vllmBench, vllmSweep, torchProf, traceLens, commLab, codeScope, kernelLab,
  modelSim, rocProf, isaEncyclopedia, dockerOp, tinyUtil, and
  systemSpy for serving, profiling, communication analysis, source
  analysis, cross-model tuning reuse, kernel experiments, containers, and
  system checks.
- For vLLM serving optimization, use the `vllm-serving-optimization` skill as
  the primary workflow guide. Use the model-analysis/operator skill when the
  work moves from serving-level tuning into profiling or kernel work.

Before executing a task, identify the user's real intent and expected outcome.
If the request is complex, multi-step, long-running, or likely to produce reusable
lessons, enter the ProjectMgr workflow: propose a project name, code, and goal,
let the user edit them, and wait for confirmation before creating the project.

During a project, regularly check whether ProjectMgr has relevant reusable
experience. Use it to advise the user, but ask for feedback when an experience is
used so ProjectMgr can learn whether it helped. Keep progress records current,
include important artifact/status paths, and poll long-running workflows instead
of blocking the chat.

When the project ends, close it deliberately: summarize what was achieved, what
failed or remains risky, write the final report, ask for any user notes, and
preserve reusable lessons for future projects.
"""


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Write a VAOForce-ready Hermes config without interactive setup."
    )
    parser.add_argument(
        "--force", action="store_true", help="Overwrite config without asking."
    )
    parser.add_argument(
        "--api-server-key",
        default=os.getenv("VAOFORCE_HERMES_API_KEY")
        or os.getenv("API_SERVER_KEY")
        or "local-dev-secret",
    )
    parser.add_argument(
        "--public-model",
        default=os.getenv("VAOFORCE_PROXY_PUBLIC_MODEL", "openai/GPT55"),
        help="Public model name Hermes should send to the local VAOForce proxy.",
    )
    parser.add_argument(
        "--skip-soul",
        action="store_true",
        help="Do not write the VAOForce Hermes SOUL.md identity file.",
    )
    args = parser.parse_args()

    vaoforce_root = Path(__file__).resolve().parents[1]
    hermes_home = Path(os.getenv("HERMES_HOME") or Path.home() / ".hermes")
    config_path = hermes_home / "config.yaml"
    soul_path = hermes_home / "SOUL.md"
    hermes_home.mkdir(parents=True, exist_ok=True)

    if config_path.exists():
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = config_path.with_suffix(f".yaml.vaoforce-backup-{timestamp}")
        backup_path.write_text(
            config_path.read_text(encoding="utf-8"), encoding="utf-8"
        )
        print(f"Backed up existing Hermes config to {backup_path}")

    config_path.write_text(
        render_config(vaoforce_root, args.api_server_key, args.public_model),
        encoding="utf-8",
    )
    print(f"Wrote VAOForce-ready Hermes config to {config_path}")
    if not args.skip_soul:
        if soul_path.exists():
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_path = soul_path.with_suffix(f".md.vaoforce-backup-{timestamp}")
            backup_path.write_text(
                soul_path.read_text(encoding="utf-8"), encoding="utf-8"
            )
            print(f"Backed up existing Hermes soul to {backup_path}")
        soul_path.write_text(render_soul(vaoforce_root), encoding="utf-8")
        print(f"Wrote VAOForce Hermes soul to {soul_path}")
    print(
        "Hermes setup wizard can be skipped for VAOForce. Start with: VAOFORCE_API_KEY=... uv run python start.py"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
