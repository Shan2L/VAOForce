#!/usr/bin/env python3
"""List and render VAOForce Hermes /goal templates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from string import Formatter
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TEMPLATE_PATH = REPO_ROOT / "goal_templates" / "vaoforce_goal_templates.json"


def load_templates(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def template_by_id(payload: dict[str, Any], template_id: str) -> dict[str, Any]:
    for template in payload.get("templates", []):
        if template.get("id") == template_id:
            return template
    available = ", ".join(t.get("id", "") for t in payload.get("templates", []))
    raise SystemExit(f"Unknown template '{template_id}'. Available: {available}")


def parse_vars(items: list[str]) -> dict[str, str]:
    values = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--var must be key=value, got: {item}")
        key, value = item.split("=", 1)
        values[key] = value
    return values


def fields_in_text(text: str) -> set[str]:
    names = set()
    formatter = Formatter()
    for _, field_name, _, _ in formatter.parse(text):
        if field_name:
            names.add(field_name)
    return names


def render_value(value: Any, variables: dict[str, str]) -> Any:
    if isinstance(value, str):
        return value.format_map(DefaultingDict(variables))
    if isinstance(value, list):
        return [render_value(item, variables) for item in value]
    if isinstance(value, dict):
        return {key: render_value(item, variables) for key, item in value.items()}
    return value


class DefaultingDict(dict):
    def __missing__(self, key: str) -> str:
        return f"{{{key}}}"


def required_placeholders(template: dict[str, Any]) -> set[str]:
    contract = template.get("contract") or {}
    names = set()
    for value in contract.values():
        if isinstance(value, str):
            names.update(fields_in_text(value))
    return names


def render_goal(template: dict[str, Any], variables: dict[str, str]) -> str:
    rendered = render_value(template.get("contract") or {}, variables)
    return "\n".join(
        [
            f"/goal {template.get('title', template.get('id', 'VAOForce Goal'))}",
            f"outcome: {rendered.get('outcome', '')}",
            f"verify: {rendered.get('verification', '')}",
            f"constraints: {rendered.get('constraints', '')}",
            f"boundaries: {rendered.get('boundaries', '')}",
            f"stop when: {rendered.get('stop_when', '')}",
        ]
    )


def cmd_list(args: argparse.Namespace) -> None:
    payload = load_templates(args.templates)
    for template in payload.get("templates", []):
        print(f"{template['id']}: {template.get('title', '')}")
        print(f"  {template.get('use_when', '')}")


def cmd_render(args: argparse.Namespace) -> None:
    payload = load_templates(args.templates)
    template = template_by_id(payload, args.template_id)
    variables = parse_vars(args.var or [])
    missing = sorted(
        name for name in required_placeholders(template) if name not in variables
    )
    if missing and not args.allow_missing:
        raise SystemExit(
            "Missing required --var values: "
            + ", ".join(missing)
            + "\nUse --allow-missing to keep placeholders in the rendered goal."
        )
    print(render_goal(template, variables))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--templates", type=Path, default=DEFAULT_TEMPLATE_PATH)
    sub = parser.add_subparsers(dest="command", required=True)

    list_parser = sub.add_parser("list", help="List available templates")
    list_parser.set_defaults(func=cmd_list)

    render_parser = sub.add_parser("render", help="Render one template as /goal text")
    render_parser.add_argument("template_id")
    render_parser.add_argument("--var", action="append", default=[])
    render_parser.add_argument("--allow-missing", action="store_true")
    render_parser.set_defaults(func=cmd_render)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
