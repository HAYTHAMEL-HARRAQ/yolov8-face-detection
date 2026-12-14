"""Face / non-face check on scikit-image's LFW subset (100 faces, 100 non-faces).

Each 25x25 grey crop is upscaled to 150 px and pasted on a 300 px grey canvas,
then scored by the highest detection confidence in the image. The same images
go through the LBP frontal-face cascade bundled with scikit-image, as a
classical baseline.

This is a small sanity check, not a detection benchmark: the crops are tight,
frontal and tiny, which is exactly what cascades are built for and far from
the full scenes YOLO was trained on. Use eval_widerface.py for the real thing.

    python scripts/eval_lfw_subset.py
"""

from pathlib import Path

import cv2
import numpy as np
import skimage
from skimage.data import lfw_subset
from skimage.feature import Cascade

from _common import save_json
from facedet import FaceDetector

UPSCALE, CANVAS, THRESHOLD = 150, 300, 0.35


def to_scene(crop: np.ndarray) -> np.ndarray:
    face = cv2.resize((crop * 255).astype(np.uint8), (UPSCALE, UPSCALE), interpolation=cv2.INTER_CUBIC)
    canvas = np.full((CANVAS, CANVAS), 114, np.uint8)
    off = (CANVAS - UPSCALE) // 2
    canvas[off:off + UPSCALE, off:off + UPSCALE] = face
    return canvas


def roc_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(pos) * len(neg)))


def main() -> None:
    crops = lfw_subset()  # first 100 are faces, last 100 are not
    scenes = [to_scene(c) for c in crops]

    detector = FaceDetector(conf=0.01)
    scores = np.array([max((f.confidence for f in detector.detect(cv2.cvtColor(s, cv2.COLOR_GRAY2BGR))), default=0.0)
                       for s in scenes])
    pos, neg = scores[:100], scores[100:]

    cascade = Cascade(str(Path(skimage.__file__).parent / "data" / "lbpcascade_frontalface_opencv.xml"))
    hits = np.array([len(cascade.detect_multi_scale(img=s / 255.0, scale_factor=1.2, step_ratio=1,
                                                     min_size=(40, 40), max_size=(CANVAS, CANVAS))) > 0
                     for s in scenes])

    # best detection rate the model reaches while keeping false alarms at or below the cascade's
    cascade_fpr = float(hits[100:].mean())
    thresholds = np.unique(scores)
    tpr_at = max(float((pos >= t).mean()) for t in thresholds if (neg >= t).mean() <= cascade_fpr)

    save_json("lfw_subset.json", {
        "dataset": "scikit-image lfw_subset: 100 face crops + 100 non-face crops, 25x25 grey",
        "protocol": f"crop upscaled to {UPSCALE}px, centred on a {CANVAS}px grey canvas; image score = max confidence",
        "yolov8n_face": {
            "roc_auc": round(roc_auc(pos, neg), 3),
            f"detection_rate@{THRESHOLD}": float((pos >= THRESHOLD).mean()),
            f"false_alarm_rate@{THRESHOLD}": float((neg >= THRESHOLD).mean()),
            "detection_rate_at_cascade_false_alarm_rate": tpr_at,
        },
        "lbp_cascade_baseline": {
            "detection_rate": float(hits[:100].mean()),
            "false_alarm_rate": cascade_fpr,
        },
    })


if __name__ == "__main__":
    main()
