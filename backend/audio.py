"""Secure local audio storage, hashing and decoder-backed metadata."""

from __future__ import annotations

import hashlib
import mimetypes
import os
import tempfile
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path

from fastapi import UploadFile

from backend.config import Settings
from backend.errors import BackendError, UnsupportedDecoderError


ALLOWED_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg"}
MIME_TYPES = {".wav": "audio/wav", ".mp3": "audio/mpeg", ".flac": "audio/flac", ".ogg": "audio/ogg"}


@dataclass(frozen=True)
class AudioMetadata:
    extension: str
    media_type: str
    file_size_bytes: int
    sha256: str
    sample_rate: int | None
    channels: int | None
    duration_seconds: float | None
    decoder_backend: str | None


def safe_extension(filename: str | None) -> str:
    extension = Path(filename or "").suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise BackendError("unsupported_format", "Only WAV, MP3, FLAC and OGG uploads are accepted by extension.", status_code=415, details={"allowed_extensions": sorted(ALLOWED_EXTENSIONS)})
    return extension


def _wav_metadata(path: Path) -> tuple[int, int, float, str]:
    try:
        with wave.open(str(path), "rb") as handle:
            sample_rate = handle.getframerate()
            channels = handle.getnchannels()
            frame_count = handle.getnframes()
            if sample_rate <= 0 or channels <= 0 or frame_count < 0:
                raise ValueError("invalid WAV metadata")
            return sample_rate, channels, frame_count / sample_rate, "wave"
    except (wave.Error, EOFError, ValueError) as exc:
        raise BackendError("invalid_audio", "The WAV file could not be decoded.", status_code=422) from exc


def _soundfile_metadata(path: Path, extension: str) -> tuple[int, int, float, str]:
    try:
        import soundfile as sf
    except ImportError as exc:
        raise UnsupportedDecoderError(extension, f"No decoder backend is installed for {extension}.") from exc
    try:
        info = sf.info(str(path))
    except Exception as exc:  # soundfile exposes backend-specific exceptions
        raise UnsupportedDecoderError(extension, f"The installed decoder cannot read {extension} files.") from exc
    return int(info.samplerate), int(info.channels), float(info.duration), "soundfile/libsndfile"


def extract_metadata(path: Path, extension: str, file_size_bytes: int, sha256: str) -> AudioMetadata:
    if extension == ".wav":
        sample_rate, channels, duration, decoder = _wav_metadata(path)
    else:
        sample_rate, channels, duration, decoder = _soundfile_metadata(path, extension)
    return AudioMetadata(
        extension=extension,
        media_type=MIME_TYPES.get(extension) or mimetypes.guess_type(path.name)[0] or "application/octet-stream",
        file_size_bytes=file_size_bytes,
        sha256=sha256,
        sample_rate=sample_rate,
        channels=channels,
        duration_seconds=duration,
        decoder_backend=decoder,
    )


def validate_metadata_limits(metadata: AudioMetadata, settings: Settings) -> None:
    if metadata.duration_seconds is not None and metadata.duration_seconds > settings.max_audio_duration_seconds:
        raise BackendError(
            "duration_too_long",
            f"Audio duration exceeds the {settings.max_audio_duration_seconds:g} second limit.",
            status_code=413,
            details={"max_audio_duration_seconds": settings.max_audio_duration_seconds},
        )


def persist_upload(upload: UploadFile, settings: Settings) -> tuple[Path, AudioMetadata, str]:
    extension = safe_extension(upload.filename)
    settings.storage_root.mkdir(parents=True, exist_ok=True)
    temp_path = settings.storage_root / f".upload-{uuid.uuid4().hex}.part"
    digest = hashlib.sha256()
    size = 0
    try:
        with temp_path.open("wb") as destination:
            while True:
                chunk = upload.file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > settings.max_upload_bytes:
                    raise BackendError("file_too_large", f"Upload exceeds the {settings.max_upload_bytes} byte limit.", status_code=413, details={"max_upload_bytes": settings.max_upload_bytes})
                digest.update(chunk)
                destination.write(chunk)
        sha256 = digest.hexdigest()
        metadata = extract_metadata(temp_path, extension, size, sha256)
        validate_metadata_limits(metadata, settings)
        stored_filename = f"{uuid.uuid4().hex}{extension}"
        final_path = settings.storage_root / stored_filename
        os.replace(temp_path, final_path)
        return final_path, metadata, stored_filename
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
