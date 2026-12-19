"""The YOLO object detector.

Runs entirely locally. Ultralytics will try to reach the internet to download
weights it does not have, which would fail on an air-gapped machine and - worse -
fail at the moment someone is relying on it. So the weights path is checked
before the model is constructed, offline mode is forced, and a missing model
produces a clear instruction rather than a network timeout.

Class mapping
-------------
The stock COCO model knows 80 everyday classes. Skyguard cares about five
operational categories, so COCO labels are mapped onto them and everything else
is discarded. Fire, smoke and damaged structures are *not* in COCO: a model
trained for them must be supplied, and until one is, this detector reports
honestly that it cannot see them rather than pretending a 'person' is smoke.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.core.config import settings
from app.models.enums import DetectionClass

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RawDetection:
    """One box as the model reported it, before any mapping or filtering."""

    label: str
    confidence: float
    x: float
    y: float
    width: float
    height: float

    @property
    def centre(self) -> tuple[float, float]:
        return self.x + self.width / 2.0, self.y + self.height / 2.0


@dataclass(frozen=True, slots=True)
class MappedDetection:
    """A detection mapped onto a Skyguard class and kept."""

    object_class: DetectionClass
    model_label: str
    confidence: float
    x: float
    y: float
    width: float
    height: float

    @property
    def centre(self) -> tuple[float, float]:
        return self.x + self.width / 2.0, self.y + self.height / 2.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "object_class": str(self.object_class),
            "model_label": self.model_label,
            "confidence": round(self.confidence, 4),
            "box": {
                "x": round(self.x, 1),
                "y": round(self.y, 1),
                "width": round(self.width, 1),
                "height": round(self.height, 1),
            },
        }


#: COCO label -> Skyguard class. Anything absent is discarded.
COCO_CLASS_MAP: dict[str, DetectionClass] = {
    "person": DetectionClass.PERSON,
    "bicycle": DetectionClass.VEHICLE,
    "car": DetectionClass.VEHICLE,
    "motorcycle": DetectionClass.VEHICLE,
    "bus": DetectionClass.VEHICLE,
    "train": DetectionClass.VEHICLE,
    "truck": DetectionClass.VEHICLE,
    "boat": DetectionClass.VEHICLE,
    "airplane": DetectionClass.VEHICLE,
}

#: Labels a purpose-trained model may provide. Matched case-insensitively and
#: by prefix, so "fire", "wildfire" and "fire_smoke" all land sensibly.
SPECIALIST_CLASS_MAP: dict[str, DetectionClass] = {
    "fire": DetectionClass.FIRE,
    "wildfire": DetectionClass.FIRE,
    "flame": DetectionClass.FIRE,
    "smoke": DetectionClass.SMOKE,
    "damaged": DetectionClass.DAMAGED_STRUCTURE,
    "damaged_building": DetectionClass.DAMAGED_STRUCTURE,
    "destroyed_building": DetectionClass.DAMAGED_STRUCTURE,
    "collapse": DetectionClass.DAMAGED_STRUCTURE,
    "rubble": DetectionClass.DAMAGED_STRUCTURE,
}

#: Classes the stock COCO model physically cannot detect. Surfaced to the UI so
#: an operator is never left believing fire detection is running when it is not.
CLASSES_REQUIRING_A_SPECIALIST_MODEL = (
    DetectionClass.FIRE,
    DetectionClass.SMOKE,
    DetectionClass.DAMAGED_STRUCTURE,
)


class DetectorUnavailable(Exception):
    """The detector cannot run, with an explanation of what to do about it."""


def map_label(label: str) -> DetectionClass | None:
    """Map a model's label onto a Skyguard class, or None to discard it."""
    lowered = label.strip().lower().replace("-", "_").replace(" ", "_")
    if lowered in COCO_CLASS_MAP:
        return COCO_CLASS_MAP[lowered]
    if lowered in SPECIALIST_CLASS_MAP:
        return SPECIALIST_CLASS_MAP[lowered]
    for prefix, mapped in SPECIALIST_CLASS_MAP.items():
        if lowered.startswith(prefix):
            return mapped
    return None


class Detector:
    """A loaded YOLO model, with a configurable confidence threshold."""

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        confidence: float | None = None,
        iou: float | None = None,
    ) -> None:
        self.model_path = Path(model_path or settings.model_path)
        self.confidence = (
            confidence if confidence is not None else settings.detection_confidence
        )
        self.iou = iou if iou is not None else settings.detection_iou
        self._model: Any = None
        self._names: dict[int, str] = {}

    # ------------------------------------------------------------------
    @property
    def model_name(self) -> str:
        return self.model_path.name

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def available_classes(self) -> list[DetectionClass]:
        """Which Skyguard classes this particular model can actually report."""
        if not self._names:
            return []
        mapped = {map_label(name) for name in self._names.values()}
        return sorted({m for m in mapped if m is not None}, key=lambda c: c.value)

    def missing_classes(self) -> list[DetectionClass]:
        available = set(self.available_classes())
        return [c for c in CLASSES_REQUIRING_A_SPECIALIST_MODEL if c not in available]

    # ------------------------------------------------------------------
    def load(self) -> None:
        """Load the weights. Raises DetectorUnavailable with what to do."""
        if self._model is not None:
            return

        if not self.model_path.exists():
            raise DetectorUnavailable(
                f"The detection model was not found at {self.model_path}.\n"
                f"Skyguard runs offline and will not download it automatically. "
                f"Fetch the weights once on a machine with internet access and "
                f"place the file at that path:\n"
                f"  python -c \"from ultralytics import YOLO; YOLO('yolov8n.pt')\"\n"
                f"then copy yolov8n.pt into ml/weights/."
            )

        # Stop Ultralytics reaching the network: on an air-gapped machine a
        # download attempt blocks until it times out, which is the worst possible
        # behaviour at the moment an operator needs a detection.
        os.environ.setdefault("YOLO_OFFLINE", "1")
        os.environ.setdefault("ULTRALYTICS_OFFLINE", "1")

        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise DetectorUnavailable(
                "Ultralytics is not installed in this environment. "
                "Install the backend requirements: pip install -r requirements.txt"
            ) from exc

        try:
            model = YOLO(str(self.model_path))
        except Exception as exc:  # pragma: no cover - corrupt weights
            raise DetectorUnavailable(
                f"The model at {self.model_path} could not be loaded: {exc}"
            ) from exc

        self._model = model
        names = getattr(model, "names", {}) or {}
        self._names = {int(k): str(v) for k, v in names.items()}
        log.info(
            "Loaded detector %s with %d labels; Skyguard classes available: %s",
            self.model_name,
            len(self._names),
            ", ".join(c.value for c in self.available_classes()) or "none",
        )
        missing = self.missing_classes()
        if missing:
            log.warning(
                "This model cannot detect %s. Those categories will not be "
                "reported until a model trained for them is supplied.",
                ", ".join(c.value for c in missing),
            )

    # ------------------------------------------------------------------
    def detect(self, frame: Any) -> list[MappedDetection]:
        """Run the model on one frame and return the detections worth keeping.

        Anything below the confidence threshold is discarded here and never
        reaches the database, so the stored record cannot be reinterpreted later
        at a lower threshold than the operator was shown.
        """
        if self._model is None:
            self.load()

        results = self._model.predict(
            source=frame,
            conf=self.confidence,
            iou=self.iou,
            verbose=False,
        )

        kept: list[MappedDetection] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                confidence = float(box.conf[0])
                # Belt and braces: the model is asked to filter, and we filter
                # again, because a threshold that is only passed to a library is
                # a threshold we are trusting a library to honour.
                if confidence < self.confidence:
                    continue
                label = self._names.get(int(box.cls[0]), str(int(box.cls[0])))
                mapped = map_label(label)
                if mapped is None:
                    continue
                x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
                kept.append(
                    MappedDetection(
                        object_class=mapped,
                        model_label=label,
                        confidence=confidence,
                        x=x1,
                        y=y1,
                        width=x2 - x1,
                        height=y2 - y1,
                    )
                )
        return kept

    def describe(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "model_path": str(self.model_path),
            "exists": self.model_path.exists(),
            "loaded": self.is_loaded,
            "confidence_threshold": self.confidence,
            "iou_threshold": self.iou,
            "available_classes": [str(c) for c in self.available_classes()],
            "missing_classes": [str(c) for c in self.missing_classes()],
            "note": (
                "Fire, smoke and damaged-structure detection need a model trained "
                "for them; the stock COCO model cannot see those categories."
                if self.missing_classes()
                else None
            ),
        }


@lru_cache(maxsize=4)
def get_detector(model_path: str | None = None, confidence: float | None = None) -> Detector:
    """A shared detector. Cached because loading weights is slow."""
    return Detector(model_path=model_path, confidence=confidence)
