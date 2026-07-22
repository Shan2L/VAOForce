#!/usr/bin/env python3
from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any


DEFAULT_BASE_URL = "https://llm-api.amd.com"


def request_json(
    url: str,
    payload: dict[str, Any],
    *,
    subscription_key: str,
    user: str,
    timeout: int,
) -> tuple[int, dict[str, Any]]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Ocp-Apim-Subscription-Key": subscription_key,
            "user": user,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(text) if text else {}
    except urllib.error.HTTPError as exc:
        text = exc.read().decode("utf-8", errors="replace")
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            payload = {"error": text}
        return exc.code, payload


def summarize_response(status: int, payload: dict[str, Any]) -> dict[str, Any]:
    choice = (payload.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    error = payload.get("error")
    response_error = ((payload.get("response") or {}).get("error") or {})
    return {
        "status": status,
        "ok": 200 <= status < 300,
        "id": payload.get("id"),
        "model": payload.get("model"),
        "object": payload.get("object"),
        "content": message.get("content"),
        "finish_reason": choice.get("finish_reason"),
        "deploymentInfo": payload.get("deploymentInfo"),
        "llmService": payload.get("llmService"),
        "message": payload.get("message")
        or (error.get("message") if isinstance(error, dict) else error)
        or response_error.get("message"),
        "usage": payload.get("usage"),
    }


def build_payload(
    args: argparse.Namespace, *, temperature: float | None = None
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": args.system},
            {"role": "user", "content": args.prompt},
        ],
        "max_completion_tokens": args.max_completion_tokens,
        "stream": False,
    }
    if temperature is not None:
        payload["temperature"] = temperature
    elif args.temperature is not None:
        payload["temperature"] = args.temperature
    return payload


def openai_url(base_url: str) -> str:
    return f"{base_url.rstrip('/')}/openai/chat/completions"


def azure_url(base_url: str, deployment_id: str) -> str:
    return f"{base_url.rstrip('/')}/azure/engines/{deployment_id}/chat/completions"


def infer_deployment_id(
    args: argparse.Namespace, subscription_key: str, user: str
) -> str | None:
    status, payload = request_json(
        openai_url(args.base_url),
        build_payload(args, temperature=args.bad_temperature),
        subscription_key=subscription_key,
        user=user,
        timeout=args.timeout,
    )
    summary = summarize_response(status, payload)
    deployment = payload.get("deploymentInfo") or {}
    deployment_id = deployment.get("id") if isinstance(deployment, dict) else None
    print("=== infer-deployment request ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return str(deployment_id) if deployment_id else None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Probe AMD LLM API OpenAI-compatible and Azure-style endpoints."
    )
    parser.add_argument("--model", default="gpt-5.6-sol")
    parser.add_argument("--prompt", default="Say hello in one sentence.")
    parser.add_argument("--system", default="You are a helpful assistant.")
    parser.add_argument(
        "--base-url", default=os.getenv("AMD_LLM_BASE_URL", DEFAULT_BASE_URL)
    )
    parser.add_argument(
        "--subscription-key", default=os.getenv("AMD_LLM_SUBSCRIPTION_KEY")
    )
    parser.add_argument("--user", default=os.getenv("AMD_LLM_USER") or getpass.getuser())
    parser.add_argument("--max-completion-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--timeout", type=int, default=45)
    parser.add_argument(
        "--mode",
        choices=["openai", "infer-deployment", "azure"],
        default="openai",
        help=(
            "openai: /openai/chat/completions; infer-deployment: trigger a small "
            "error; azure: /azure/engines/{deployment_id}/chat/completions"
        ),
    )
    parser.add_argument("--deployment-id", default="")
    parser.add_argument(
        "--bad-temperature",
        type=float,
        default=0.7,
        help="Temperature used by infer-deployment to trigger AzureOpenAI deploymentInfo errors.",
    )
    args = parser.parse_args()

    if not args.subscription_key:
        print(
            "Missing subscription key. Set AMD_LLM_SUBSCRIPTION_KEY or pass --subscription-key.",
            file=sys.stderr,
        )
        return 2

    if args.mode == "infer-deployment":
        deployment_id = infer_deployment_id(args, args.subscription_key, args.user)
        if deployment_id:
            print(f"\nDEPLOYMENT_ID={deployment_id}")
            return 0
        return 1

    if args.mode == "azure":
        deployment_id = args.deployment_id
        if not deployment_id:
            deployment_id = infer_deployment_id(args, args.subscription_key, args.user) or ""
        if not deployment_id:
            print(
                "No deployment id available. Pass --deployment-id or use --mode infer-deployment first.",
                file=sys.stderr,
            )
            return 1
        url = azure_url(args.base_url, deployment_id)
    else:
        url = openai_url(args.base_url)

    status, payload = request_json(
        url,
        build_payload(args),
        subscription_key=args.subscription_key,
        user=args.user,
        timeout=args.timeout,
    )
    print(json.dumps(summarize_response(status, payload), ensure_ascii=False, indent=2))
    return 0 if 200 <= status < 300 else 1


if __name__ == "__main__":
    raise SystemExit(main())
