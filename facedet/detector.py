"""Face detector with two interchangeable backends.

* ``onnx``  - onnxruntime + the NumPy pipeline in ``ops.py``. Small install,
  no PyTorch, used by the API, the Docker image and the CLI by default.
* ``torch`` - the original Ultralytics checkpoint. Needs ``ultralytics``.
  Kept as the reference the ONNX path is checked against.
"""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import ops

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
DEFAULT_ONNX = MODELS_DIR / "face_yolov8n.onnx"
DEFAULT_PT = MODELS_DIR / "face_yolov8n.pt"

DEFAULT_CONF = 0.35
DEFAULT_IOU = 0.5


@dataclass(frozen=True)
class Face:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    def as_int_box(self) -> tuple[int, int, int, int]:
        return round(self.x1), round(self.y1), round(self.x2), round(self.y2)

    def to_dict(self) -> dict:
        d = {k: round(v, 1) for k, v in asdict(self).items()}
        d["confidence"] = round(self.confidence, 4)
        return d


def resolve_model(path: str | os.PathLike | None, backend: str) -> tuple[Path, str]:
    """Pick the weights file and the backend that can run it."""
    path = path or os.environ.get("FACEDET_MODEL")
    if path:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"model not found: {path}")
        inferred = "torch" if path.suffix == ".pt" else "onnx"
        if backend not in ("auto", inferred):
            raise ValueError(f"backend '{backend}' cannot run {path.name}")
        return path, inferred

    if backend in ("auto", "onnx") and DEFAULT_ONNX.exists():
        return DEFAULT_ONNX, "onnx"
    if backend in ("auto", "torch") and DEFAULT_PT.exists():
        return DEFAULT_PT, "torch"
    raise FileNotFoundError(f"no model for backend '{backend}' in {MODELS_DIR}")


class FaceDetector:
    """Detect faces in BGR images (the layout OpenCV reads them in).

    >>> detector = FaceDetector()
    >>> faces = detector.detect(cv2.imread("group.jpg"))
    """

    def __init__(
        self,
        model_path: str | os.PathLike | None = None,
        backend: str = "auto",
        conf: float = DEFAULT_CONF,
        iou: float = DEFAULT_IOU,
        imgsz: int = 640,
        max_det: int = 300,
    ) -> None:
        if backend not in ("auto", "onnx", "torch"):
            raise ValueError("backend must be 'auto', 'onnx' or 'torch'")
        self.model_path, self.backend = resolve_model(model_path, backend)
        self.conf, self.iou, self.imgsz, self.max_det = conf, iou, imgsz, max_det
        self.last_inference_ms = 0.0

        if self.backend == "onnx":
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._session = ort.InferenceSession(
                str(self.model_path), options, providers=["CPUExecutionProvider"]
            )
            self._input_name = self._session.get_inputs()[0].name
            shape = self._session.get_inputs()[0].shape
            if isinstance(shape[-1], int):  # fixed-size export: pad to a full square
                self.imgsz, self._stride = shape[-1], None
            else:  # dynamic export: pad only to a multiple of the model stride
                self._stride = 32
        else:
            try:
                from ultralytics import YOLO
            except ImportError as exc:  # pragma: no cover - depends on the install
                raise ImportError(
                    "the torch backend needs ultralytics: pip install -r requirements-torch.txt"
                ) from exc
            self._yolo = YOLO(str(self.model_path), task="detect")

    def detect(
        self, image_bgr: np.ndarray, conf: float | None = None, iou: float | None = None
    ) -> list[Face]:
        if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError("expected an HxWx3 BGR image")
        conf = self.conf if conf is None else conf
        iou = self.iou if iou is None else iou

        start = time.perf_counter()
        if self.backend == "onnx":
            boxes, scores = self._detect_onnx(image_bgr, conf, iou)
        else:
            boxes, scores = self._detect_torch(image_bgr, conf, iou)
        self.last_inference_ms = (time.perf_counter() - start) * 1000

        return [Face(*map(float, b), float(s)) for b, s in zip(boxes, scores)]

    def _detect_onnx(self, image, conf, iou):
        tensor, ratio, pad = ops.to_input_tensor(image, self.imgsz, self._stride)
        (output,) = self._session.run(None, {self._input_name: tensor})
        boxes, scores = ops.decode(output, conf, iou, self.max_det)
        return ops.scale_boxes(boxes, ratio, pad, image.shape), scores

    def _detect_torch(self, image, conf, iou):
        result = self._yolo.predict(
            image, conf=conf, iou=iou, imgsz=self.imgsz, max_det=self.max_det, verbose=False
        )[0]
        return result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()

    def __repr__(self) -> str:
        return f"FaceDetector(backend={self.backend!r}, model={self.model_path.name!r}, conf={self.conf}, iou={self.iou})"
