"""Reading frames, and accepting uploaded footage safely.

Three kinds of source, all reduced to the same thing - a frame the detector can
look at:

``FILE``/``SAMPLE``  a video file on disk, opened with OpenCV.
``RTSP``             a network stream from a camera or a ground station.
``WEBCAM``/``PHONE`` frames pushed in from the browser as JPEG. A phone has no
                     RTSP server, but every phone browser can open its camera
                     and post a frame, so this is how a phone becomes a video
                     source with nothing to install.

Upload safety
-------------
An uploaded file is attacker-controlled. The checks here are deliberately
belt-and-braces: the size is capped while the bytes are still streaming (so a
declared Content-Length cannot lie), the extension must be on an allowlist, the
leading bytes must match a known container signature (so a renamed executable is
refused), and the stored name is generated from the hash - the operator's
filename is kept only as a label and is never used as a path.
"""
from __future__ import annotations

import hashlib
import logging
import os
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Iterator

from app.core.config import settings

log = logging.getLogger(__name__)

#: Containers Skyguard will accept. Anything else is refused by name as well as
#: by signature, because the two checks fail in different ways.
ALLOWED_VIDEO_EXTENSIONS = frozenset({".mp4", ".m4v", ".mov", ".avi", ".mkv", ".webm"})
ALLOWED_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png"})

#: (offset, magic bytes) pairs that identify a container we accept.
_SIGNATURES: tuple[tuple[int, bytes], ...] = (
    (4, b"ftyp"),  # MP4 / M4V / MOV
    (0, b"RIFF"),  # AVI
    (0, b"\x1a\x45\xdf\xa3"),  # Matroska / WebM
    (0, b"\xff\xd8\xff"),  # JPEG
    (0, b"\x89PNG\r\n\x1a\n"),  # PNG
)

CHUNK_SIZE = 1024 * 1024


class VideoError(Exception):
    """Something is wrong with the file or stream, phrased for the operator."""

    def __init__(self, message: str, *, status: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status = status


def looks_like_media(head: bytes) -> bool:
    """True when the leading bytes match a container signature we accept."""
    return any(head[offset : offset + len(magic)] == magic for offset, magic in _SIGNATURES)


@dataclass(frozen=True, slots=True)
class StoredFile:
    path: Path
    size_bytes: int
    sha256: str


def storage_path(*parts: str) -> Path:
    directory = settings.storage_dir.joinpath(*parts[:-1]) if len(parts) > 1 else settings.storage_dir
    directory.mkdir(parents=True, exist_ok=True)
    return directory / parts[-1]


def save_upload(
    stream: BinaryIO,
    *,
    filename: str,
    max_bytes: int | None = None,
) -> StoredFile:
    """Stream an upload to disk, refusing anything suspicious as it arrives.

    The file is written to a temporary name first and only moved into place once
    every check has passed, so a rejected upload never leaves a playable file
    behind.
    """
    limit = max_bytes or settings.max_upload_bytes
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_VIDEO_EXTENSIONS | ALLOWED_IMAGE_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_VIDEO_EXTENSIONS))
        raise VideoError(
            f"\"{Path(filename).name}\" is not a video Skyguard can read. "
            f"Accepted file types: {allowed}."
        )

    incoming = storage_path("footage", f"incoming-{secrets.token_hex(8)}{suffix}")
    digest = hashlib.sha256()
    total = 0
    head = b""
    try:
        with incoming.open("wb") as handle:
            while True:
                chunk = stream.read(CHUNK_SIZE)
                if not chunk:
                    break
                total += len(chunk)
                # Checked while streaming: a declared Content-Length is a claim,
                # not a fact, and the disk fills up either way.
                if total > limit:
                    raise VideoError(
                        f"That file is larger than the {limit // (1024 * 1024)} MB "
                        f"upload limit.",
                        status=413,
                    )
                if not head:
                    head = chunk[:32]
                    if not looks_like_media(head):
                        raise VideoError(
                            f"\"{Path(filename).name}\" does not look like a video "
                            f"or image file inside, whatever its name says. It was "
                            f"not saved."
                        )
                digest.update(chunk)
                handle.write(chunk)
    except VideoError:
        incoming.unlink(missing_ok=True)
        raise
    except OSError as exc:
        incoming.unlink(missing_ok=True)
        raise VideoError(f"The file could not be saved: {exc}", status=500) from exc

    if total == 0:
        incoming.unlink(missing_ok=True)
        raise VideoError("That file is empty.")

    checksum = digest.hexdigest()
    # Named from the content hash: the operator's filename is a label, never a
    # path, so "../../etc/passwd.mp4" cannot become a path.
    final = storage_path("footage", f"{checksum}{suffix}")
    if final.exists():
        incoming.unlink(missing_ok=True)
    else:
        os.replace(incoming, final)
    return StoredFile(path=final, size_bytes=total, sha256=checksum)


# --------------------------------------------------------------------------
# Frame reading
# --------------------------------------------------------------------------
def _require_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise VideoError(
            "OpenCV is not installed, so video files and streams cannot be read. "
            "Install the backend requirements: pip install -r requirements.txt",
            status=503,
        ) from exc
    return cv2


def probe(path: str | Path) -> dict[str, Any]:
    """Frame size, frame rate and duration of a video file."""
    cv2 = _require_cv2()
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise VideoError(
            "That video could not be opened. It may use a codec this machine "
            "does not have."
        )
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS)) or 0.0
        frames = float(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 0.0
        return {
            "frame_width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or None,
            "frame_height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or None,
            "frames_per_second": round(fps, 3) or None,
            "duration_seconds": round(frames / fps, 2) if fps > 0 and frames > 0 else None,
            "frame_count": int(frames) or None,
        }
    finally:
        capture.release()


def decode_image(data: bytes) -> Any:
    """Turn JPEG/PNG bytes from the browser into a frame the detector can read."""
    cv2 = _require_cv2()
    import numpy as np

    if not looks_like_media(data[:32]):
        raise VideoError("That frame is not a JPEG or PNG image.")
    frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise VideoError("That frame could not be decoded as an image.")
    return frame


def iter_frames(
    path: str | Path,
    *,
    every_n: int = 1,
    start_frame: int = 0,
    max_frames: int | None = None,
) -> Iterator[tuple[int, float, Any]]:
    """Yield ``(frame_number, timestamp_seconds, frame)`` from a video file.

    ``every_n`` exists because running the model on all 30 frames a second is
    both pointless and too slow on a field laptop - a person on a rooftop is
    still there a third of a second later.
    """
    cv2 = _require_cv2()
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise VideoError(
            "That video could not be opened. It may use a codec this machine "
            "does not have."
        )
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS)) or 25.0
        if start_frame:
            capture.set(cv2.CAP_PROP_POS_FRAMES, float(start_frame))
        number = start_frame
        yielded = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            if (number - start_frame) % max(1, every_n) == 0:
                yield number, number / fps, frame
                yielded += 1
                if max_frames is not None and yielded >= max_frames:
                    return
            number += 1
    finally:
        capture.release()
