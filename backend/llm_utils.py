
from typing import Any


def content_to_text(content: Any) -> str:
    """Convert LangChain message content blocks into plain text."""

    if content is None:
        return ""

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []

        for block in content:
            if isinstance(block, str):
                parts.append(block)

            elif isinstance(block, dict):
                if block.get("type") in (None, "text"):
                    text = block.get("text")
                    if isinstance(text, str):
                        parts.append(text)

            else:
                text = getattr(block, "text", None)
                if isinstance(text, str):
                    parts.append(text)

        return "".join(parts)

    return str(content)

def user_facing_error(exc: Exception) -> str:
    """Return a safe, actionable message without exposing provider internals."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    message = str(exc).lower()

    if code == 503 or "503" in message or "unavailable" in message:
        return (
            "The Gemini service is temporarily unavailable. "
            "Please retry in a moment. Your previously uploaded documents "
            "and saved sessions have not been deleted."
        )

    if code == 429 or "429" in message or "resource_exhausted" in message:
        return (
            "The AI provider's request or quota limit has been reached. "
            "Please wait briefly and try again."
        )

    if code in (401, 403) or "permission_denied" in message or "unauthorized" in message:
        return (
            "The AI provider rejected the request. Check that the API key "
            "is valid and that the model is enabled for this project."
        )

    if "timeout" in message or "timed out" in message:
        return (
            "The AI provider did not respond before the request timed out. "
            "Please retry."
        )

    return (
        "PaPEER could not complete this request because an AI or retrieval "
        "service returned an error. Please retry. The application log contains "
        "the technical details."
    )
