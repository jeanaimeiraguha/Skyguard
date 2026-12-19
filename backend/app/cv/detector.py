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

Backends
--------
Two, chosen from the weights file's extension:

``.onnx``  onnxruntime, falling back to OpenCV's DNN module. This is the
           deployment default: about 40 MB of dependencies instead of the
           ~2.5 GB PyTorch brings, no CUDA toolchain, and a faster cold start -
           which matters because the model is loaded on a field laptop, not a
           training rig. Export the weights once on a connected machine
           (``YOLO('yolov8n.pt').export(format='onnx')``) and copy the file over.
``.pt``    Ultralytics, for a workstation that already has PyTorch.

Both produce the same ``MappedDetection`` objects, so nothing downstream knows
or cares which one ran.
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
    #: The model's own class index. Kept so an ONNX export, whose outputs are
    #: numbered rather than named, can be matched against a labels file.
    class_id: int | None = None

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



#: YOLOv8 ONNX exports take a square letterboxed image; 640 is the stock size.
ONNX_INPUT_SIZE = 640


def _letterbox(frame: Any, size: int) -> tuple[Any, float, float, float]:
    """Resize keeping aspect ratio and pad to a square, as the export expects.

    Returns the padded image plus the scale and padding, which are needed to map
    boxes back onto the original frame. Getting this wrong puts every box in the
    wrong place, so the inverse transform lives right next to the forward one.
    """
    import cv2
    import numpy as np

    height, width = frame.shape[:2]
    scale = min(size / height, size / width)
    new_w, new_h = int(round(width * scale)), int(round(height * scale))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_x = (size - new_w) / 2
    pad_y = (size - new_h) / 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    top, left = int(round(pad_y - 0.1)), int(round(pad_x - 0.1))
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas, scale, pad_x, pad_y


def _nms(boxes: list[list[float]], scores: list[float], threshold: float) -> list[int]:
    """Plain greedy non-maximum suppression over xywh boxes."""
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    keep: list[int] = []
    while order:
        best = order.pop(0)
        keep.append(best)
        bx, by, bw, bh = boxes[best]
        survivors = []
        for index in order:
            cx, cy, cw, ch = boxes[index]
            inter_w = max(0.0, min(bx + bw, cx + cw) - max(bx, cx))
            inter_h = max(0.0, min(by + bh, cy + ch) - max(by, cy))
            intersection = inter_w * inter_h
            union = bw * bh + cw * ch - intersection
            if union <= 0 or intersection / union <= threshold:
                survivors.append(index)
        order = survivors
    return keep


def decode_yolo_output(
    raw: Any,
    *,
    confidence: float,
    iou: float,
    scale: float,
    pad_x: float,
    pad_y: float,
    frame_width: int,
    frame_height: int,
) -> list[RawDetection]:
    """Turn a YOLOv8 ONNX tensor into boxes in original-frame pixels.

    The export's shape is (1, 4 + num_classes, num_anchors): the first four rows
    are centre-x, centre-y, width and height in letterboxed pixels, and the rest
    are per-class scores with no separate objectness term.
    """
    import numpy as np

    array = np.asarray(raw)
    if array.ndim == 3:
        array = array[0]
    if array.shape[0] < array.shape[1]:
        array = array.transpose()  # -> (anchors, 4 + classes)

    boxes_xywh = array[:, :4]
    class_scores = array[:, 4:]
    best_class = class_scores.argmax(axis=1)
    best_score = class_scores.max(axis=1)
    hits = np.nonzero(best_score >= confidence)[0]
    if hits.size == 0:
        return []

    boxes: list[list[float]] = []
    scores: list[float] = []
    classes: list[int] = []
    for index in hits:
        cx, cy, w, h = (float(v) for v in boxes_xywh[index])
        # Undo the letterbox: remove the padding, then the scale.
        x = (cx - w / 2 - pad_x) / scale
        y = (cy - h / 2 - pad_y) / scale
        boxes.append([x, y, w / scale, h / scale])
        scores.append(float(best_score[index]))
        classes.append(int(best_class[index]))

    kept: list[RawDetection] = []
    for index in _nms(boxes, scores, iou):
        x, y, w, h = boxes[index]
        # Clamp to the frame: a box half outside the image is a real detection
        # of something at the edge, not a reason to throw it away.
        x1 = max(0.0, min(x, frame_width - 1.0))
        y1 = max(0.0, min(y, frame_height - 1.0))
        x2 = max(0.0, min(x + w, float(frame_width)))
        y2 = max(0.0, min(y + h, float(frame_height)))
        if x2 - x1 < 1.0 or y2 - y1 < 1.0:
            continue
        kept.append(
            RawDetection(
                class_id=classes[index],
                label=str(classes[index]),
                confidence=scores[index],
                x=x1,
                y=y1,
                width=x2 - x1,
                height=y2 - y1,
            )
        )
    return kept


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
        self._backend: str = "none"
        self._input_name: str | None = None

    # ------------------------------------------------------------------
    @property
    def model_name(self) -> str:
        return self.model_path.name

    @property
    def backend(self) -> str:
        """Which inference engine is loaded: onnxruntime, opencv, ultralytics."""
        return self._backend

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
                f"Prepare the file once on a machine with internet access:\n"
                f"  python -c \"from ultralytics import YOLO; "
                f"YOLO('yolov8n.pt').export(format='onnx')\"\n"
                f"then copy yolov8n.onnx into ml/weights/."
            )

        if self.model_path.suffix.lower() == ".onnx":
            self._load_onnx()
        else:
            self._load_ultralytics()

        log.info(
            "Loaded detector %s via %s with %d labels; Skyguard classes "
            "available: %s",
            self.model_name,
            self._backend,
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

    def _load_labels(self) -> dict[int, str]:
        """Read the class names that sit beside an ONNX file.

        An ONNX export carries no label names, only indices. Without the names
        there is no way to tell class 0 from class 2, and a detector that cannot
        name what it saw is worse than no detector - so a missing labels file is
        a hard error, not a silent fallback to numbers.
        """
        candidates = [
            self.model_path.with_suffix(".names"),
            self.model_path.with_suffix(".txt"),
            self.model_path.parent / "labels.txt",
        ]
        for candidate in candidates:
            if candidate.exists():
                names = [
                    line.strip()
                    for line in candidate.read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.startswith("#")
                ]
                if names:
                    return dict(enumerate(names))
        raise DetectorUnavailable(
            f"{self.model_path.name} has no labels file next to it, so Skyguard "
            f"cannot tell which class each detection is. Save the model's class "
            f"names, one per line, as {self.model_path.with_suffix('.names').name} "
            f"in the same folder."
        )

    def _load_onnx(self) -> None:
        self._names = self._load_labels()
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            self._load_opencv_dnn()
            return
        try:
            import onnxruntime as ort

            session = ort.InferenceSession(
                str(self.model_path), providers=["CPUExecutionProvider"]
            )
        except Exception as exc:  # pragma: no cover - corrupt or unsupported file
            raise DetectorUnavailable(
                f"The model at {self.model_path} could not be loaded by "
                f"onnxruntime: {exc}"
            ) from exc
        self._model = session
        self._input_name = session.get_inputs()[0].name
        self._backend = "onnxruntime"

    def _load_opencv_dnn(self) -> None:
        try:
            import cv2
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise DetectorUnavailable(
                "Neither onnxruntime nor OpenCV is installed, so no ONNX model "
                "can be run. Install the backend requirements: "
                "pip install -r requirements.txt"
            ) from exc
        try:
            net = cv2.dnn.readNetFromONNX(str(self.model_path))
        except Exception as exc:  # pragma: no cover - corrupt file
            raise DetectorUnavailable(
                f"The model at {self.model_path} could not be loaded by OpenCV: {exc}"
            ) from exc
        self._model = net
        self._backend = "opencv"

    def _load_ultralytics(self) -> None:
        # Stop Ultralytics reaching the network: on an air-gapped machine a
        # download attempt blocks until it times out, which is the worst possible
        # behaviour at the moment an operator needs a detection.
        os.environ.setdefault("YOLO_OFFLINE", "1")
        os.environ.setdefault("ULTRALYTICS_OFFLINE", "1")

        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise DetectorUnavailable(
                f"{self.model_path.name} is a PyTorch checkpoint and Ultralytics "
                f"is not installed. Either install the optional PyTorch extras, "
                f"or export the model to ONNX, which is the lighter option this "
                f"deployment prefers:\n"
                f"  python -c \"from ultralytics import YOLO; "
                f"YOLO('{self.model_path.name}').export(format='onnx')\""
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
        self._backend = "ultralytics"

    # ------------------------------------------------------------------
    def detect(self, frame: Any) -> list[MappedDetection]:
        """Run the model on one frame and return the detections worth keeping.

        Anything below the confidence threshold is discarded here and never
        reaches the database, so the stored record cannot be reinterpreted later
        at a lower threshold than the operator was shown.
        """
        if self._model is None:
            self.load()

        raw = (
            self._detect_ultralytics(frame)
            if self._backend == "ultralytics"
            else self._detect_onnx(frame)
        )

        kept: list[MappedDetection] = []
        for detection in raw:
            # Belt and braces: the model is asked to filter, and we filter again,
            # because a threshold that is only passed to a library is a threshold
            # we are trusting a library to honour.
            if detection.confidence < self.confidence:
                continue
            label = detection.label
            if detection.class_id is not None:
                label = self._names.get(detection.class_id, label)
            mapped = map_label(label)
            if mapped is None:
                continue
            kept.append(
                MappedDetection(
                    object_class=mapped,
                    model_label=label,
                    confidence=detection.confidence,
                    x=detection.x,
                    y=detection.y,
                    width=detection.width,
                    height=detection.height,
                )
            )
        return kept

    def _detect_ultralytics(self, frame: Any) -> list[RawDetection]:
        results = self._model.predict(
            source=frame, conf=self.confidence, iou=self.iou, verbose=False
        )
        raw: list[RawDetection] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                class_id = int(box.cls[0])
                x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
                raw.append(
                    RawDetection(
                        label=self._names.get(class_id, str(class_id)),
                        confidence=float(box.conf[0]),
                        x=x1,
                        y=y1,
                        width=x2 - x1,
                        height=y2 - y1,
                        class_id=class_id,
                    )
                )
        return raw

    def _detect_onnx(self, frame: Any) -> list[RawDetection]:
        import numpy as np

        height, width = frame.shape[:2]
        padded, scale, pad_x, pad_y = _letterbox(frame, ONNX_INPUT_SIZE)
        # BGR -> RGB, HWC -> CHW, 0..255 -> 0..1, as the export expects.
        blob = padded[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        blob = np.ascontiguousarray(blob[None])

        if self._backend == "onnxruntime":
            output = self._model.run(None, {self._input_name: blob})[0]
        else:
            self._model.setInput(blob)
            output = self._model.forward()

        return decode_yolo_output(
            output,
            confidence=self.confidence,
            iou=self.iou,
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            frame_width=width,
            frame_height=height,
        )

    def describe(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "model_path": str(self.model_path),
            "exists": self.model_path.exists(),
            "loaded": self.is_loaded,
            "backend": self._backend,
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
