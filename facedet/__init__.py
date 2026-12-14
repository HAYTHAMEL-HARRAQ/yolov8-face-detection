"""YOLOv8n face detection: inference, API, CLI."""

__version__ = "1.0.0"

from .detector import Face, FaceDetector  # noqa: E402

__all__ = ["Face", "FaceDetector", "__version__"]
