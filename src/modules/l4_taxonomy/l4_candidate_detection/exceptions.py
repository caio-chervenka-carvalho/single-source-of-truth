"""Domain exceptions for L4 candidate detection."""


class L4CandidateDetectionError(Exception):
    """Base exception for candidate-detection failures."""


class CandidateDetectionInputError(L4CandidateDetectionError):
    """Raised when candidate-detection inputs are missing or inconsistent."""


class CandidateDetectionConfigurationError(L4CandidateDetectionError):
    """Raised when candidate-detection configuration is invalid."""
