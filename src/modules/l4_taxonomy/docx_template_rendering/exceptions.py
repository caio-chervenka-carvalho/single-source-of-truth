"""Exceptions for deterministic DOCX template rendering."""


class DocxTemplateRenderingError(Exception):
    """Base error for DOCX template rendering failures."""


class DocxTemplateRenderingInputError(DocxTemplateRenderingError):
    """Raised when input artifacts or template files are invalid."""


class DocxTemplateRenderingValidationError(DocxTemplateRenderingError):
    """Raised when a generated DOCX fails deterministic validation."""


class DocxTemplateRenderingSaveError(DocxTemplateRenderingError):
    """Raised when a DOCX output cannot be saved or reopened."""
