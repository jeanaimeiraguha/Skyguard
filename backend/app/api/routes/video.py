"""Video sources and detections.

Four ways to give Skyguard something to look at:

* upload a video file,
* point it at an RTSP stream,
* use the laptop webcam or a phone camera - the browser opens the camera and
  posts frames here, which is the only way a phone can be a source without
  installing anything on it,
* use one of the bundled sample clips.

``POST /video/sources/{id}/frame`` is the one that does the real work for live
sources: one JPEG in, the model's detections out, with each one placed on the
ground if the drone's position allowed it.
"""
from __future__ import annotations

from typing import Annotated, Any

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import require
from app.core.config import settings
from app.core.permissions import Permission
from app.cv import video as video_io
from app.cv.detector import DetectorUnavailable, get_detector
from app.db.session import get_db
from app.models.enums import AuditAction, DetectionClass, VideoSourceKind
from app.models.fleet import Drone, Mission
from app.models.identity import User
from app.models.surveillance import Detection, VideoSource
from app.services import audit
from app.services import detection_pipeline as pipeline

router = APIRouter(tags=["video"])

#: A live camera frame is small; anything much bigger than this is not a frame.
MAX_FRAME_BYTES = 8 * 1024 * 1024


def _fail(exc: video_io.VideoError) -> HTTPException:
    return HTTPException(status_code=exc.status, detail=exc.message)


class VideoSourceRead(BaseModel):
    id: int
    name: str
    kind: str
    uri: str
    original_filename: str | None
    content_type: str | None
    size_bytes: int | None
    sha256: str | None
    is_encrypted: bool
    duration_seconds: float | None
    frame_width: int | None
    frame_height: int | None
    frames_per_second: float | None
    mission_id: int | None
    detection_count: int = 0

    @classmethod
    def of(cls, source: VideoSource, *, detection_count: int = 0) -> VideoSourceRead:
        return cls(
            id=source.id,
            name=source.name,
            kind=str(source.kind),
            # Never expose where the file sits on disk; the operator does not
            # need it and an attacker should not have it.
            uri=source.uri if source.kind is VideoSourceKind.RTSP else f"source:{source.id}",
            original_filename=source.original_filename,
            content_type=source.content_type,
            size_bytes=source.size_bytes,
            sha256=source.sha256,
            is_encrypted=source.is_encrypted,
            duration_seconds=source.duration_seconds,
            frame_width=source.frame_width,
            frame_height=source.frame_height,
            frames_per_second=source.frames_per_second,
            mission_id=source.mission_id,
            detection_count=detection_count,
        )


class StreamSourceCreate(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    kind: VideoSourceKind
    uri: str = Field(default="", max_length=500)
    mission_id: int | None = None
    frame_width: int | None = Field(default=None, ge=16, le=8192)
    frame_height: int | None = Field(default=None, ge=16, le=8192)

    @field_validator("kind")
    @classmethod
    def _only_live_kinds(cls, value: VideoSourceKind) -> VideoSourceKind:
        if value in (VideoSourceKind.FILE, VideoSourceKind.SAMPLE):
            raise ValueError("Upload a file instead of registering it as a stream.")
        return value

    @field_validator("uri")
    @classmethod
    def _rtsp_uri_looks_right(cls, value: str) -> str:
        cleaned = value.strip()
        if cleaned and not cleaned.startswith(("rtsp://", "rtsps://", "http://", "https://")):
            raise ValueError(
                "A stream address must start with rtsp:// (or http:// for an "
                "MJPEG camera)."
            )
        return cleaned


# --------------------------------------------------------------------------
# Sources
# --------------------------------------------------------------------------
@router.get("/video/sources", summary="Video sources")
def list_sources(
    db: Session = Depends(get_db),
    _: User = Depends(require(Permission.VIDEO_READ)),
) -> dict[str, Any]:
    counts = dict(
        db.execute(
            select(Detection.video_source_id, func.count(Detection.id)).group_by(
                Detection.video_source_id
            )
        ).all()
    )
    rows = db.scalars(select(VideoSource).order_by(VideoSource.id.desc())).all()
    return {
        "items": [
            VideoSourceRead.of(row, detection_count=counts.get(row.id, 0)) for row in rows
        ]
    }


@router.post(
    "/video/sources",
    status_code=status.HTTP_201_CREATED,
    summary="Register a live stream, webcam or phone camera",
)
def create_stream_source(
    payload: StreamSourceCreate,
    request: Request,
    db: Session = Depends(get_db),
    actor: User = Depends(require(Permission.VIDEO_UPLOAD)),
) -> VideoSourceRead:
    if payload.kind is VideoSourceKind.RTSP and not payload.uri:
        raise HTTPException(
            status_code=422, detail="An RTSP source needs a stream address."
        )
    source = VideoSource(
        name=payload.name.strip(),
        kind=payload.kind,
        # A browser camera has no address: frames are pushed to this source's
        # own endpoint, so the URI records that rather than being left blank.
        uri=payload.uri or "browser-camera",
        mission_id=payload.mission_id,
        frame_width=payload.frame_width,
        frame_height=payload.frame_height,
        uploaded_by_user_id=actor.id,
    )
    db.add(source)
    db.flush()
    audit.record(
        db,
        action=AuditAction.VIDEO_UPLOADED,
        summary=f'{actor.email} registered the {payload.kind} video source "{source.name}"',
        actor=actor,
        subject_type="video_source",
        subject_id=source.id,
        request=request,
        detail={"kind": str(payload.kind)},
    )
    db.commit()
    db.refresh(source)
    return VideoSourceRead.of(source)


@router.post(
    "/video/sources/upload",
    status_code=status.HTTP_201_CREATED,
    summary="Upload recorded footage",
)
async def upload_footage(
    request: Request,
    file: Annotated[UploadFile, File(description="A video file")],
    name: Annotated[str, Form(max_length=120)] = "",
    mission_id: Annotated[int | None, Form()] = None,
    db: Session = Depends(get_db),
    actor: User = Depends(require(Permission.VIDEO_UPLOAD)),
) -> VideoSourceRead:
    if not file.filename:
        raise HTTPException(status_code=422, detail="No file was sent.")
    try:
        stored = video_io.save_upload(file.file, filename=file.filename)
    except video_io.VideoError as exc:
        # The refusal is audited: a rejected upload is worth knowing about.
        audit.record(
            db,
            action=AuditAction.VIDEO_UPLOADED,
            summary=f"{actor.email} tried to upload {file.filename!r} and it was refused",
            actor=actor,
            success=False,
            request=request,
            detail={"reason": exc.message},
        )
        db.commit()
        raise _fail(exc) from exc

    details: dict[str, Any] = {}
    try:
        details = video_io.probe(stored.path)
    except video_io.VideoError as exc:
        # The file saved and passed its checks; we just cannot read its metadata
        # on this machine. Say so rather than refusing a usable file.
        details = {"probe_error": exc.message}

    source = VideoSource(
        name=(name.strip() or file.filename),
        kind=VideoSourceKind.FILE,
        uri=str(stored.path),
        original_filename=file.filename,
        content_type=file.content_type,
        size_bytes=stored.size_bytes,
        sha256=stored.sha256,
        is_encrypted=False,
        mission_id=mission_id,
        duration_seconds=details.get("duration_seconds"),
        frame_width=details.get("frame_width"),
        frame_height=details.get("frame_height"),
        frames_per_second=details.get("frames_per_second"),
        uploaded_by_user_id=actor.id,
    )
    db.add(source)
    db.flush()
    audit.record(
        db,
        action=AuditAction.VIDEO_UPLOADED,
        summary=f'{actor.email} uploaded footage "{source.name}"',
        actor=actor,
        subject_type="video_source",
        subject_id=source.id,
        request=request,
        detail={
            "original_filename": file.filename,
            "size_bytes": stored.size_bytes,
            "sha256": stored.sha256,
            **({"probe_error": details["probe_error"]} if "probe_error" in details else {}),
        },
    )
    db.commit()
    db.refresh(source)
    return VideoSourceRead.of(source)


# --------------------------------------------------------------------------
# Detection
# --------------------------------------------------------------------------
@router.get("/detection/status", summary="Is the detector ready?")
def detection_status(
    _: User = Depends(require(Permission.DETECTION_READ)),
) -> dict[str, Any]:
    """What the dashboard shows instead of pretending detection is running."""
    detector = get_detector()
    described = detector.describe()
    ready = described["exists"]
    reason: str | None = None
    if not ready:
        reason = (
            f"No detection model is installed at {described['model_path']}. "
            f"Export one once on a machine with internet access and copy it in; "
            f"Skyguard will not download it by itself."
        )
    else:
        try:
            detector.load()
            described = detector.describe()
        except DetectorUnavailable as exc:
            ready = False
            reason = str(exc)
    return {
        **described,
        "ready": ready,
        "reason": reason,
        "classes_it_can_see": described["available_classes"],
        "classes_it_cannot_see": described["missing_classes"],
    }


@router.post("/video/sources/{source_id}/frame", summary="Analyse one camera frame")
async def analyse_frame(
    source_id: int,
    request: Request,
    frame: Annotated[UploadFile, File(description="A JPEG or PNG frame")],
    mission_id: Annotated[int | None, Form()] = None,
    drone_id: Annotated[int | None, Form()] = None,
    frame_number: Annotated[int, Form(ge=0)] = 0,
    video_timestamp_seconds: Annotated[float, Form(ge=0)] = 0.0,
    db: Session = Depends(get_db),
    actor: User = Depends(require(Permission.VIDEO_UPLOAD)),
) -> dict[str, Any]:
    source = db.get(VideoSource, source_id)
    if source is None:
        raise HTTPException(status_code=404, detail="That video source does not exist.")

    data = await frame.read(MAX_FRAME_BYTES + 1)
    if len(data) > MAX_FRAME_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"A frame may not be larger than {MAX_FRAME_BYTES // (1024 * 1024)} MB.",
        )
    try:
        image = video_io.decode_image(data)
    except video_io.VideoError as exc:
        raise _fail(exc) from exc

    height, width = image.shape[:2]
    if source.frame_width != width or source.frame_height != height:
        source.frame_width, source.frame_height = width, height

    mission = db.get(Mission, mission_id) if mission_id else None
    drone = db.get(Drone, drone_id) if drone_id else (
        db.get(Drone, mission.drone_id) if mission and mission.drone_id else None
    )

    context = pipeline.context_from_drone(
        drone,
        frame_number=frame_number,
        video_timestamp_seconds=video_timestamp_seconds,
        frame_width=width,
        frame_height=height,
    )
    try:
        detections, alerts = pipeline.analyse_frame(
            db,
            image,
            context=context,
            video_source=source,
            mission=mission,
            drone=drone,
        )
    except DetectorUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return {
        "frame_width": width,
        "frame_height": height,
        "detections": [
            pipeline.detection_to_dict(d, frame_width=width, frame_height=height)
            for d in detections
        ],
        "alerts_raised": len(alerts),
        "threshold_used": settings.detection_confidence,
    }


@router.get("/detections", summary="Detections, most recent first")
def list_detections(
    mission_id: int | None = Query(None),
    video_source_id: int | None = Query(None),
    object_class: DetectionClass | None = Query(None),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
    _: User = Depends(require(Permission.DETECTION_READ)),
) -> dict[str, Any]:
    conditions = []
    if mission_id is not None:
        conditions.append(Detection.mission_id == mission_id)
    if video_source_id is not None:
        conditions.append(Detection.video_source_id == video_source_id)
    if object_class is not None:
        conditions.append(Detection.object_class == object_class)

    total = db.scalar(select(func.count(Detection.id)).where(*conditions)) or 0
    rows = db.scalars(
        select(Detection)
        .where(*conditions)
        .order_by(Detection.detected_at.desc(), Detection.id.desc())
        .limit(limit)
        .offset(offset)
    ).all()

    sizes = {
        row.id: (row.frame_width, row.frame_height)
        for row in db.scalars(select(VideoSource)).all()
    }
    items = []
    for detection in rows:
        width, height = sizes.get(detection.video_source_id or -1, (None, None))
        items.append(
            pipeline.detection_to_dict(detection, frame_width=width, frame_height=height)
        )
    return {"items": items, "total": total, "limit": limit, "offset": offset}
