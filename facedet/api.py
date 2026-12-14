"""FastAPI service: JSON detection, annotated images and a browser demo.

Run with ``facedet serve`` or ``uvicorn facedet.api:app``.
Settings come from the environment:

* ``FACEDET_MODEL``        - path to a .onnx or .pt file (default: models/face_yolov8n.onnx)
* ``FACEDET_BACKEND``      - auto | onnx | torch
* ``FACEDET_MAX_UPLOAD_MB`` - upload size limit, default 10
* ``FACEDET_CORS_ORIGINS`` - comma-separated origins allowed to call the API
  from other sites. Empty by default: only the bundled page can.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from . import __version__
from .detector import Face, FaceDetector
from .visualize import MODES, render

STATIC_DIR = Path(__file__).parent / "static"
MAX_UPLOAD_BYTES = int(float(os.environ.get("FACEDET_MAX_UPLOAD_MB", "10")) * 1024 * 1024)
MAX_SIDE = 4096  # bigger images are downscaled before detection; boxes are mapped back

_detector: FaceDetector | None = None


def get_detector() -> FaceDetector:
    global _detector
    if _detector is None:
        _detector = FaceDetector(backend=os.environ.get("FACEDET_BACKEND", "auto"))
    return _detector


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_detector()  # load the model once at startup, not on the first request
    yield


app = FastAPI(
    title="Face detection API",
    version=__version__,
    description="YOLOv8n face detector served with onnxruntime.",
    lifespan=lifespan,
)

_origins = [o.strip() for o in os.environ.get("FACEDET_CORS_ORIGINS", "").split(",") if o.strip()]
if _origins:
    from fastapi.middleware.cors import CORSMiddleware

    app.add_middleware(CORSMiddleware, allow_origins=_origins, allow_methods=["GET", "POST"], allow_headers=["*"])

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


async def read_image(upload: UploadFile) -> np.ndarray:
    data = await upload.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"image larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
    if not data:
        raise HTTPException(400, "empty upload")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "could not decode the image (use JPEG, PNG, BMP or WebP)")
    return image


def detect_capped(image: np.ndarray, conf: float, iou: float):
    """Detect on a downscaled copy of very large images, then scale boxes back."""
    detector = get_detector()
    scale = min(1.0, MAX_SIDE / max(image.shape[:2]))
    work = image if scale == 1.0 else cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    faces = detector.detect(work, conf=conf, iou=iou)
    if scale != 1.0:
        faces = [Face(f.x1 / scale, f.y1 / scale, f.x2 / scale, f.y2 / scale, f.confidence) for f in faces]
    return faces, detector.last_inference_ms


ConfQ = Query(None, ge=0.01, le=0.99, description="confidence threshold (default from the server)")
IouQ = Query(None, ge=0.05, le=0.95, description="NMS IoU threshold")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict:
    d = get_detector()
    return {"status": "ok", "backend": d.backend, "model": d.model_path.name, "input_size": d.imgsz}


@app.post("/api/detect")
async def detect(image: UploadFile = File(...), conf: float | None = ConfQ, iou: float | None = IouQ) -> dict:
    img = await read_image(image)
    d = get_detector()
    faces, ms = detect_capped(img, conf if conf is not None else d.conf, iou if iou is not None else d.iou)
    h, w = img.shape[:2]
    return {
        "count": len(faces),
        "faces": [f.to_dict() for f in faces],
        "image": {"width": w, "height": h},
        "inference_ms": round(ms, 1),
    }


@app.post("/api/annotate", responses={200: {"content": {"image/jpeg": {}}}})
async def annotate(
    image: UploadFile = File(...),
    mode: str = Query("box", description=f"one of {', '.join(MODES)}"),
    conf: float | None = ConfQ,
    iou: float | None = IouQ,
) -> Response:
    if mode not in MODES:
        raise HTTPException(422, f"mode must be one of {', '.join(MODES)}")
    img = await read_image(image)
    d = get_detector()
    faces, _ = detect_capped(img, conf if conf is not None else d.conf, iou if iou is not None else d.iou)
    ok, buf = cv2.imencode(".jpg", render(img, faces, mode), [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:  # pragma: no cover
        raise HTTPException(500, "could not encode the result")
    return Response(buf.tobytes(), media_type="image/jpeg", headers={"X-Face-Count": str(len(faces))})
