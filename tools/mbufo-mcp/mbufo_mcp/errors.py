"""Typed errors. Handlers raise these; the dispatcher converts them to
``is_error`` tool results (never protocol errors for expected failures)."""
from __future__ import annotations


class ToolError(Exception):
    """Expected, user-correctable failure -> isError result."""

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint

    def render(self) -> str:
        return f"{self.message} ({self.hint})" if self.hint else self.message


class BackendError(ToolError):
    """Backend HTTP failure translated to a tool error."""

    def __init__(self, message: str, *, status: int | None = None, hint: str | None = None) -> None:
        super().__init__(message, hint=hint)
        self.status = status


class CapabilityUnavailable(ToolError):
    """No loaded model for a capability, or admin switch is off."""


class InvalidArgs(ToolError):
    """Argument validation failure before any backend call."""
