from __future__ import annotations

import os
import sys

import openai


def main() -> int:
    api_key = os.getenv("VAOFORCE_API_KEY") or os.getenv("AMD_LLM_API_KEY")
    if not api_key:
        print("Missing VAOFORCE_API_KEY or AMD_LLM_API_KEY", file=sys.stderr)
        return 2

    base_url = os.getenv("VAOFORCE_PROXY_BASE_URL", "https://llm-api.amd.com/OnPrem")
    model = os.getenv("VAOFORCE_PROXY_UPSTREAM_MODEL", "GPT-oss-20B")
    user = os.getenv("VAOFORCE_PROXY_USER", os.getenv("USER", "unknown"))

    client = openai.OpenAI(
        base_url=base_url,
        api_key="dummy",
        default_headers={
            "Ocp-Apim-Subscription-Key": api_key,
            "user": user,
        },
    )

    response = client.chat.completions.create(
        model=model,
        max_completion_tokens=200,
        temperature=0.7,
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {
                "role": "user",
                "content": "Reply with one short sentence: connection test ok.",
            },
        ],
    )

    print("OK")
    print("model:", response.model)
    print("message:", response.choices[0].message.content)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
