# VAOForce Persistent Goal Templates

Hermes `/goal` keeps a standing objective alive across turns. VAOForce uses goal
templates for long optimization workflows where the agent would otherwise need
repeated "keep going" prompts.

Each template is a Hermes completion contract with:

- `outcome`: the end state that must be true.
- `verification`: concrete artifact, command, or report evidence that proves it.
- `constraints`: what the agent must not break.
- `boundaries`: tools, files, containers, or workspaces in scope.
- `stop_when`: when the agent should stop and ask for input.

Templates live in `vaoforce_goal_templates.json`.

## Recommended Templates

- `vllm-serving-sweep`: tune vLLM serving parameters with `vllmSweep`.
- `operator-signature-extraction`: summarize torch profiler traces and extract
  semantic operator input signatures.
- `tracelens-profiling-analysis`: produce TraceLens-backed bottleneck reports.
- `kernellab-candidate-loop`: iterate on replayable kernelLab candidates.
- `commlab-collective-analysis`: analyze multi-rank collective bottlenecks.
- `model-similarity-comparison`: compare two models for vLLM performance/tuning
  reuse using `modelSim` evidence layers.

## Usage

List templates:

```bash
python scripts/goal_templates/render_goal_template.py list
```

Render a template:

```bash
python scripts/goal_templates/render_goal_template.py render operator-signature-extraction \
  --var trace_path=/path/to/rank0.pt.trace.json.gz \
  --var operator_focus='moe|fused_moe' \
  --var target_operator='vllm::moe_forward'
```

Then paste the rendered `/goal` command into Hermes, or let the agent use it as
the completion contract when starting a long VAOForce project.

## Agent Rules

- Use these templates only for multi-step work that should continue across turns.
- Do not use `/goal` for a single read-only lookup or one-shot command.
- Fill placeholders with known project/container/artifact paths before setting a
  goal.
- If required placeholders are unknown, ask one targeted question or choose a
  narrower template.
