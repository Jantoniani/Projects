"""Filesystem artifact helpers for dry-run outputs and run records."""

from pathlib import Path
import json

from src.config import AppConfig
from src.models import AgentRunResult
from src.utils.redaction import redact_sensitive_data, redact_string


def write_text_file(path: Path, content: str) -> Path:
    """Write UTF-8 text content to a file, creating parent directories."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def save_run_artifacts(
    result: AgentRunResult,
    *,
    config: AppConfig,
    email_body: str | None = None,
) -> dict[str, str]:
    """Persist latest run/email artifacts and return JSON-safe paths."""

    config.outputs_dir.mkdir(parents=True, exist_ok=True)
    run_path = config.outputs_dir / "latest_run.json"
    artifact_paths: dict[str, str] = {"run_json": str(run_path)}

    email_path: Path | None = None
    if email_body is not None:
        email_path = config.outputs_dir / "latest_email.txt"
        artifact_paths["email_txt"] = str(email_path)

    result_with_paths = result.model_copy(update={"artifact_paths": artifact_paths})
    sanitized_payload = redact_sensitive_data(
        result_with_paths.model_dump(mode="json"),
        secrets=[config.tavily_mcp_auth_token],
    )
    write_text_file(run_path, json.dumps(sanitized_payload, indent=2))

    if email_path is not None and email_body is not None:
        write_text_file(
            email_path,
            redact_string(email_body, secrets=[config.tavily_mcp_auth_token]),
        )

    return artifact_paths
