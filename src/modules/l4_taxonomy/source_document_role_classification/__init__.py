"""Source document role classification stage."""

from .main import classify_source_document_role
from .models import (
    EstimatedL4Cardinality,
    LLMRoleClassification,
    RoleSignal,
    RoleSignalCategory,
    SourceDocumentRoleClassificationMetadata,
    SourceDocumentRoleClassificationResult,
)

__all__ = [
    "EstimatedL4Cardinality",
    "LLMRoleClassification",
    "RoleSignal",
    "RoleSignalCategory",
    "SourceDocumentRoleClassificationMetadata",
    "SourceDocumentRoleClassificationResult",
    "classify_source_document_role",
]
