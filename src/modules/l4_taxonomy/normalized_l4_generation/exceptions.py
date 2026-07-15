"""Exceptions for normalized L4 generation."""

from exceptions.base import SSTError


class NormalizedL4GenerationError(SSTError):
    """Base error for normalized L4 generation failures."""


class NormalizedL4GenerationInputError(NormalizedL4GenerationError):
    """Raised when normalized L4 generation inputs are invalid."""


class NormalizedL4GenerationValidationError(NormalizedL4GenerationError):
    """Raised when a normalized L4 output fails validation."""

