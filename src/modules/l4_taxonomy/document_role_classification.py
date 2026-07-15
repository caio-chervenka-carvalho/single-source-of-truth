"""Compatibility exports for the source document role classification stage."""

from .source_document_role_classification import (
    EstimatedL4Cardinality,
    LLMRoleClassification,
    RoleSignal,
    RoleSignalCategory,
    SourceDocumentRoleClassificationMetadata,
    SourceDocumentRoleClassificationResult,
    classify_source_document_role,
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
