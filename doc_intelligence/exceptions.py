"""Custom exceptions for the Document Intelligence library."""

from __future__ import annotations


class DocIntelligenceError(Exception):
    """Base exception for all Document Intelligence errors."""


class NotFoundError(DocIntelligenceError):
    """Raised when a requested resource (KB, document, conversation) does not exist."""


class ConflictError(DocIntelligenceError):
    """Raised when creating a resource conflicts with an existing one."""


class ValidationError(DocIntelligenceError, ValueError):
    """Raised when input parameters or state are invalid."""


class UnsupportedFileError(ValidationError):
    """Raised when an uploaded document format is not supported."""


class ExtractionError(DocIntelligenceError):
    """Raised when text cannot be extracted from a document."""


class ConfigurationError(DocIntelligenceError):
    """Raised when required configuration (such as an API key) is missing."""


class ProviderError(DocIntelligenceError):
    """Raised when an upstream LLM or embedding provider returns an error."""
