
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
