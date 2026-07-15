"""Domain exceptions for primary/support boundary detection."""


class PrimarySupportBoundaryError(Exception):
    """Base exception for primary/support boundary detection failures."""


class PrimarySupportBoundaryInputError(PrimarySupportBoundaryError):
    """Raised when runtime inputs are missing or inconsistent."""


class PrimarySupportBoundaryValidationError(PrimarySupportBoundaryError):
    """Raised when a proposed boundary result violates business invariants."""
