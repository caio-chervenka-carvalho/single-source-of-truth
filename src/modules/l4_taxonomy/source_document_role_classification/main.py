"""Public entry point for source document role classification."""

from collections.abc import Mapping
from typing import Any

from configuration.settings import Settings

from .models import SourceDocumentRoleClassificationResult
from .service import RoleClassifier, SourceDocumentRoleClassificationService


def classify_source_document_role(
    document_text: str,
    payload: Mapping[str, Any] | None = None,
    *,
    settings: Settings | None = None,
    llm_classifier: RoleClassifier | None = None,
) -> SourceDocumentRoleClassificationResult:
    """Classify the complete source document before L4 candidate detection.

    The function returns a valid structured result even when AI invocation fails. Tests and batch
    runners may inject ``llm_classifier`` to avoid external network calls.
    """

    service = SourceDocumentRoleClassificationService(
        settings=settings,
        llm_classifier=llm_classifier,
    )
    return service.classify(document_text=document_text, payload=payload)
