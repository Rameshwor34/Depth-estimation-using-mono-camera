"""Application-specific errors exposed through consistent HTTP responses."""


class JobNotFoundError(LookupError):
    """Raised when a requested analysis job does not exist."""


class InvalidUploadError(ValueError):
    """Raised when an uploaded file is not an accepted image."""
