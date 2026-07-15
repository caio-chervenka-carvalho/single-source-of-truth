"""Grounded OpenAI fallback for sparse failure-document content."""

from __future__ import annotations

import json
import os
from typing import Any


def build_openai_failure_content(
    *,
    grounding_payload: dict[str, Any],
) -> dict[str, str] | None:
    """Return failure-template fields from grounded inputs when OpenAI is configured."""

    if not os.getenv("OPENAI_API_KEY"):
        return None

    from langchain_openai import ChatOpenAI

    model_name = os.getenv("SST_FAILURE_DOCX_OPENAI_MODEL", "gpt-4.1-mini")
    model = ChatOpenAI(model=model_name, temperature=0)
    response = model.invoke(
        [
            (
                "system",
                (
                    "You write concise failure-document content from provided diagnostics only. "
                    "Do not invent procedural steps, systems, transactions, evidence, or actions. "
                    "Return only valid JSON with introduction_purpose, failure_reason, and "
                    "sub_process_general_concepts string fields."
                ),
            ),
            (
                "human",
                json.dumps(grounding_payload, ensure_ascii=False, indent=2),
            ),
        ]
    )
    content = getattr(response, "content", "")
    if not isinstance(content, str):
        return None
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    return {
        "introduction_purpose": _text(payload.get("introduction_purpose")),
        "failure_reason": _text(payload.get("failure_reason")),
        "sub_process_general_concepts": _text(payload.get("sub_process_general_concepts")),
    }


def _text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()
