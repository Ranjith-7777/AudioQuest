"""Structured backend errors."""

from __future__ import annotations

from typing import Any


class BackendError(Exception):
    def __init__(self, code: str, message: str, *, status_code: int = 400, details: Any = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details = details


class UnsupportedDecoderError(BackendError):
    def __init__(self, extension: str, message: str):
        super().__init__("unsupported_decoder", message, status_code=415, details={"extension": extension})


class DuplicateAudioError(BackendError):
    def __init__(self, existing_id: str, sha256: str):
        super().__init__("duplicate_audio", "An audio recording with the same content hash already exists.", status_code=409, details={"existing_audio_id": existing_id, "sha256": sha256})


class NotFoundError(BackendError):
    def __init__(self, resource: str, identifier: str):
        super().__init__("not_found", f"{resource} '{identifier}' was not found.", status_code=404)
