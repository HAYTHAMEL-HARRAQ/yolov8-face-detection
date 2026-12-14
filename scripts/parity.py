"""Check that the ONNX + NumPy pipeline matches the Ultralytics reference.

Runs both backends on the same images and matches boxes greedily by IoU.
Needs ultralytics (pip install -r requirements-torch.txt).

    python scripts/parity.py [image or folder ...]
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import skimage
from skimage.data import lfw_subset

from _common import save_json
from facedet import FaceDetector
from facedet.ops import box_iou

CONF = 0.35


def default_images() -> list[tuple[str, np.ndarray]]:
    import ultralytics  # its two sample photos are non-square, which exercises the letterbox

    assets = Path(ultralytics.__file__).parent / "assets"
    images = [(f.name, cv2.imread(str(f))) for f in sorted(assets.glob("*.jpg"))]
    images.append(("astronaut.png", cv2.imread(str(Path(skimage.__file__).parent / "data" / "astronaut.png"))))
    for i, crop in enumerate(lfw_subset()):  # LFW crops on a canvas, as in eval_lfw_subset.py
        face = cv2.resize((crop * 255).astype(np.uint8), (150, 150), interpolation=cv2.INTER_CUBIC)
        canvas = np.full((300, 300), 114, np.uint8)
        canvas[75:225, 75:225] = face
        images.append((f"lfw_{i:03d}", cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)))
    return images


def from_paths(paths: list[str]):
    for p in map(Path, paths):
        files = sorted(p.rglob("*.jp*g")) + sorted(p.rglob("*.png")) if p.is_dir() else [p]
        for f in files:
            img = cv2.imread(str(f))
            if img is not None:
                yield f.name, img


def main() -> None:
    images = list(from_paths(sys.argv[1:])) if len(sys.argv) > 1 else default_images()
    onnx = FaceDetector(backend="onnx", conf=CONF)
    torch = FaceDetector(backend="torch", conf=CONF)

    same_count, ious, conf_diffs, n_onnx, n_torch = 0, [], [], 0, 0
    for _, img in images:
        a, b = onnx.detect(img), torch.detect(img)
        n_onnx, n_torch = n_onnx + len(a), n_torch + len(b)
        same_count += len(a) == len(b)
        if a and b:
            bb = np.array([[f.x1, f.y1, f.x2, f.y2] for f in b])
            used = set()
            for f in a:
                iou = box_iou(np.array([f.x1, f.y1, f.x2, f.y2]), bb)
                iou[list(used)] = -1
                j = int(iou.argmax())
                if iou[j] > 0.5:
                    used.add(j)
                    ious.append(float(iou[j]))
                    conf_diffs.append(abs(f.confidence - b[j].confidence))

    save_json("parity.json", {
        "images": len(images),
        "conf_threshold": CONF,
        "faces_onnx": n_onnx,
        "faces_torch": n_torch,
        "images_with_same_face_count": same_count,
        "matched_boxes": len(ious),
        "mean_iou_matched": round(float(np.mean(ious)), 4) if ious else None,
        "min_iou_matched": round(float(np.min(ious)), 4) if ious else None,
        "mean_abs_conf_diff": round(float(np.mean(conf_diffs)), 4) if conf_diffs else None,
        "note": "both sides letterbox to the long side 640 and pad to a multiple of 32",
    })


if __name__ == "__main__":
    main()
