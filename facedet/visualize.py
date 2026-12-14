"""Drawing and anonymising detected faces."""

from __future__ import annotations

from collections.abc import Iterable

import cv2
import numpy as np

from .detector import Face

MODES = ("box", "blur", "pixelate")
BOX_COLOR = (80, 200, 120)  # BGR


def _clip(face: Face, shape) -> tuple[int, int, int, int]:
    h, w = shape[:2]
    x1, y1, x2, y2 = face.as_int_box()
    return max(0, x1), max(0, y1), min(w, x2), min(h, y2)


def draw_boxes(image: np.ndarray, faces: Iterable[Face], show_conf: bool = True) -> np.ndarray:
    out = image.copy()
    thickness = max(2, round(min(out.shape[:2]) / 300))
    for face in faces:
        x1, y1, x2, y2 = _clip(face, out.shape)
        cv2.rectangle(out, (x1, y1), (x2, y2), BOX_COLOR, thickness)
        if show_conf:
            label = f"{face.confidence:.2f}"
            scale = thickness / 3
            (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            top = max(0, y1 - th - base - 4)
            cv2.rectangle(out, (x1, top), (x1 + tw + 6, top + th + base + 4), BOX_COLOR, -1)
            cv2.putText(out, label, (x1 + 3, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), 1, cv2.LINE_AA)
    return out


def anonymize(image: np.ndarray, faces: Iterable[Face], mode: str = "blur") -> np.ndarray:
    """Blur or pixelate every face region (handy for privacy-safe photos)."""
    if mode not in ("blur", "pixelate"):
        raise ValueError("mode must be 'blur' or 'pixelate'")
    out = image.copy()
    for face in faces:
        x1, y1, x2, y2 = _clip(face, out.shape)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        roi = out[y1:y2, x1:x2]
        if mode == "blur":
            k = max(3, (max(roi.shape[:2]) // 2) | 1)  # odd kernel scaled to the face
            out[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
        else:
            small = cv2.resize(roi, (8, 8), interpolation=cv2.INTER_LINEAR)
            out[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
    return out


def render(image: np.ndarray, faces: list[Face], mode: str = "box") -> np.ndarray:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    return draw_boxes(image, faces) if mode == "box" else anonymize(image, faces, mode)
