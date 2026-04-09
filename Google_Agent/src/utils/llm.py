"""Small OpenAI helper with graceful fallback behavior."""

from typing import Any
import json
import logging

from src.config import AppConfig


logger = logging.getLogger(__name__)


def call_openai_json(
    *,
    config: AppConfig,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.2,
) -> tuple[dict[str, Any] | None, str | None]:
    """Request a JSON object from OpenAI and return (payload, error_message)."""

    if not config.openai_api_key:
        return None, "OPENAI_API_KEY is not configured; using deterministic fallback."

    try:
        from openai import OpenAI
    except Exception as exc:
        return None, f"OpenAI SDK import failed; using deterministic fallback. Details: {exc}"

    try:
        client = OpenAI(api_key=config.openai_api_key)
        response = client.chat.completions.create(
            model=config.openai_model,
            temperature=temperature,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = response.choices[0].message.content or "{}"
        payload = json.loads(content)
        if not isinstance(payload, dict):
            return None, "OpenAI returned JSON that was not an object; using fallback."
        return payload, None
    except Exception as exc:
        logger.warning("OpenAI JSON call failed: %s", exc)
        return None, f"OpenAI call failed; using deterministic fallback. Details: {exc}"
