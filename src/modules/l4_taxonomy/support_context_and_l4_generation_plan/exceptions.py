"""Exceptions for support-context classification and L4 generation planning."""

from exceptions.base import SSTError


class SupportContextPlanningError(SSTError):
    """Base error for support-context and planning failures."""


class SupportContextPlanningInputError(SupportContextPlanningError):
    """Raised when upstream planning inputs are invalid."""


class SupportContextPlanningValidationError(SupportContextPlanningError):
    """Raised when a planning result fails validation."""

