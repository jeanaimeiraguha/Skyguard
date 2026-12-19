"""Video sources, detections, zones and alerts.

Design notes
------------
* A zone's polygon is a JSON list of ``[latitude, longitude]`` pairs. Like a
  mission route it is always read and written whole - drawn on the map, tested
  against a detection, printed in a report - so a child table would add joins
  without adding anything.
* A ``Detection`` stores both the pixel box and, where the drone's position was
  known, the ground position it was projected to. Keeping both means a report
  can show the box on the frame *and* the marker on the map, and a detection
  whose position could not be worked out is visibly missing a position rather
  than silently placed at 0,0.
* An ``Alert`` records which rule raised it and which detection triggered it, so
  "why did this alert appear?" is answerable afterwards.
* Operator decisions live in ``AlertAction``, one row per decision, never
  overwritten. The alert's current state is a summary of those rows; the rows
  are the record.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import JSON

from app.db.base import Base, TimestampMixin, UtcDateTime
from app.models.enums import (
    AlertActionKind,
    AlertSeverity,
    AlertState,
    DetectionClass,
    VideoSourceKind,
    ZoneKind,
)
from app.models.identity import User


def _enum(enum_cls: type, length: int) -> Enum:
    return Enum(enum_cls, native_enum=False, length=length, validate_strings=True)


class VideoSource(Base, TimestampMixin):
    """Something the detector can read frames from."""

    __tablename__ = "video_sources"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    kind: Mapped[VideoSourceKind] = mapped_column(_enum(VideoSourceKind, 12), nullable=False)

    #: A file path for FILE/SAMPLE, a URL for RTSP, a device index for WEBCAM.
    uri: Mapped[str] = mapped_column(String(500), nullable=False)
    #: Original upload name, kept separate from the stored path so a report can
    #: show what the operator recognises without exposing the filesystem layout.
    original_filename: Mapped[str | None] = mapped_column(String(260))
    content_type: Mapped[str | None] = mapped_column(String(80))
    size_bytes: Mapped[int | None] = mapped_column(Integer)
    sha256: Mapped[str | None] = mapped_column(String(64), index=True)
    is_encrypted: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    duration_seconds: Mapped[float | None] = mapped_column(Float)
    frame_width: Mapped[int | None] = mapped_column(Integer)
    frame_height: Mapped[int | None] = mapped_column(Integer)
    frames_per_second: Mapped[float | None] = mapped_column(Float)

    uploaded_by_user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL")
    )
    mission_id: Mapped[int | None] = mapped_column(
        ForeignKey("missions.id", ondelete="SET NULL"), index=True
    )

    detections: Mapped[list["Detection"]] = relationship(
        back_populates="video_source", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:  # pragma: no cover
        return f"<VideoSource {self.id} {self.name!r} {self.kind}>"


class Detection(Base):
    """One object the model found in one frame, above the confidence threshold.

    Detections below the configured threshold are discarded, never stored, so
    the table cannot be used to quietly lower the threshold after the fact.
    """

    __tablename__ = "detections"
    __table_args__ = (
        Index("ix_detections_mission_time", "mission_id", "detected_at"),
        Index("ix_detections_class_conf", "object_class", "confidence"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    video_source_id: Mapped[int | None] = mapped_column(
        ForeignKey("video_sources.id", ondelete="CASCADE"), index=True
    )
    mission_id: Mapped[int | None] = mapped_column(
        ForeignKey("missions.id", ondelete="SET NULL"), index=True
    )
    drone_id: Mapped[int | None] = mapped_column(ForeignKey("drones.id", ondelete="SET NULL"))

    detected_at: Mapped[datetime] = mapped_column(UtcDateTime, nullable=False, index=True)
    #: Position within the video, so a replay can jump straight to the frame.
    video_timestamp_seconds: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    frame_number: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    object_class: Mapped[DetectionClass] = mapped_column(_enum(DetectionClass, 24), nullable=False)
    #: The model's own label, kept because it is more specific than our class
    #: (e.g. "truck" rather than VEHICLE) and a reviewer may need it.
    model_label: Mapped[str | None] = mapped_column(String(60))
    confidence: Mapped[float] = mapped_column(Float, nullable=False)

    # Bounding box in pixels, top-left origin.
    box_x: Mapped[float] = mapped_column(Float, nullable=False)
    box_y: Mapped[float] = mapped_column(Float, nullable=False)
    box_width: Mapped[float] = mapped_column(Float, nullable=False)
    box_height: Mapped[float] = mapped_column(Float, nullable=False)

    # Where on the ground this was, when the drone's position was known.
    latitude: Mapped[float | None] = mapped_column(Float)
    longitude: Mapped[float | None] = mapped_column(Float)
    #: How the ground position was arrived at, or why there is none.
    position_source: Mapped[str | None] = mapped_column(String(40))

    is_simulated: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    model_name: Mapped[str | None] = mapped_column(String(80))
    threshold_used: Mapped[float | None] = mapped_column(Float)

    video_source: Mapped[VideoSource | None] = relationship(back_populates="detections")
    alerts: Mapped[list["Alert"]] = relationship(back_populates="detection")

    @property
    def has_position(self) -> bool:
        return self.latitude is not None and self.longitude is not None

    def __repr__(self) -> str:  # pragma: no cover
        return f"<Detection {self.id} {self.object_class} {self.confidence:.2f}>"


class Zone(Base, TimestampMixin):
    """An area drawn on the map that alert rules are evaluated against."""

    __tablename__ = "zones"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    kind: Mapped[ZoneKind] = mapped_column(_enum(ZoneKind, 16), nullable=False)
    #: [[lat, lon], [lat, lon], ...] - at least three vertices.
    polygon: Mapped[list[list[float]]] = mapped_column(JSON, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    severity: Mapped[AlertSeverity] = mapped_column(
        _enum(AlertSeverity, 10), default=AlertSeverity.MEDIUM, nullable=False
    )
    #: Which classes raise an alert inside this zone. Empty means every class.
    watch_classes: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    description: Mapped[str | None] = mapped_column(Text)

    created_by_user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL")
    )

    alerts: Mapped[list["Alert"]] = relationship(back_populates="zone")

    @property
    def vertices(self) -> list[tuple[float, float]]:
        return [(float(point[0]), float(point[1])) for point in self.polygon]

    def watches(self, object_class: DetectionClass) -> bool:
        if not self.watch_classes:
            return True
        return str(object_class) in self.watch_classes

    def __repr__(self) -> str:  # pragma: no cover
        return f"<Zone {self.id} {self.name!r} {self.kind}>"


class Alert(Base, TimestampMixin):
    """Something an operator is asked to decide about."""

    __tablename__ = "alerts"
    __table_args__ = (Index("ix_alerts_state_created", "state", "created_at"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    rule: Mapped[str] = mapped_column(String(80), nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    severity: Mapped[AlertSeverity] = mapped_column(
        _enum(AlertSeverity, 10), default=AlertSeverity.MEDIUM, nullable=False, index=True
    )
    state: Mapped[AlertState] = mapped_column(
        _enum(AlertState, 16), default=AlertState.OPEN, nullable=False, index=True
    )

    detection_id: Mapped[int | None] = mapped_column(
        ForeignKey("detections.id", ondelete="SET NULL"), index=True
    )
    zone_id: Mapped[int | None] = mapped_column(ForeignKey("zones.id", ondelete="SET NULL"))
    mission_id: Mapped[int | None] = mapped_column(
        ForeignKey("missions.id", ondelete="SET NULL"), index=True
    )
    drone_id: Mapped[int | None] = mapped_column(ForeignKey("drones.id", ondelete="SET NULL"))

    latitude: Mapped[float | None] = mapped_column(Float)
    longitude: Mapped[float | None] = mapped_column(Float)
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    #: Set when an operator acts; the actions themselves are the real record.
    resolved_at: Mapped[datetime | None] = mapped_column(UtcDateTime)
    resolved_by_user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL")
    )

    detection: Mapped[Detection | None] = relationship(back_populates="alerts")
    zone: Mapped[Zone | None] = relationship(back_populates="alerts")
    actions: Mapped[list["AlertAction"]] = relationship(
        back_populates="alert", cascade="all, delete-orphan", order_by="AlertAction.id"
    )

    @property
    def is_open(self) -> bool:
        return self.state is AlertState.OPEN

    def __repr__(self) -> str:  # pragma: no cover
        return f"<Alert {self.id} {self.rule} {self.state}>"


class AlertAction(Base):
    """One operator decision on one alert: who, what, when and why.

    Rows are only ever appended. Changing an alert's state writes a new action;
    it never edits an old one, so the sequence of decisions stays readable.
    """

    __tablename__ = "alert_actions"

    id: Mapped[int] = mapped_column(primary_key=True)
    alert_id: Mapped[int] = mapped_column(
        ForeignKey("alerts.id", ondelete="CASCADE"), index=True, nullable=False
    )
    actor_user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), index=True
    )
    actor_email: Mapped[str | None] = mapped_column(String(320))
    actor_role: Mapped[str | None] = mapped_column(String(16))

    kind: Mapped[AlertActionKind] = mapped_column(_enum(AlertActionKind, 16), nullable=False)
    note: Mapped[str | None] = mapped_column(Text)
    acted_at: Mapped[datetime] = mapped_column(UtcDateTime, nullable=False, index=True)
    #: The state the alert moved to, so the history reads without recomputation.
    resulting_state: Mapped[AlertState] = mapped_column(_enum(AlertState, 16), nullable=False)

    alert: Mapped[Alert] = relationship(back_populates="actions")
    actor: Mapped[User | None] = relationship()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": str(self.kind),
            "actor_email": self.actor_email,
            "actor_role": self.actor_role,
            "note": self.note,
            "acted_at": self.acted_at.isoformat(),
            "resulting_state": str(self.resulting_state),
        }
