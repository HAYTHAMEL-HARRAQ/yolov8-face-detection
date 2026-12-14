"""Render the README sample images from scikit-image's public-domain / CC0 photos.

    python scripts/make_samples.py
"""

import cv2
import numpy as np
from skimage import data

from _common import ROOT
from facedet import FaceDetector
from facedet.visualize import render

OUT = ROOT / "docs" / "samples"


def load(name: str) -> np.ndarray:
    img = getattr(data, name)()
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def caption(img: np.ndarray, text: str) -> np.ndarray:
    bar = np.full((36, img.shape[1], 3), 22, np.uint8)
    cv2.putText(bar, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 235, 235), 1, cv2.LINE_AA)
    return np.vstack([img, bar])


def row(images: list[np.ndarray], height: int = 360, gap: int = 8) -> np.ndarray:
    scaled = [cv2.resize(im, (round(im.shape[1] * height / im.shape[0]), height)) for im in images]
    spacer = np.full((height, gap, 3), 255, np.uint8)
    parts = []
    for im in scaled:
        parts += [im, spacer]
    return np.hstack(parts[:-1])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    det = FaceDetector()

    astronaut = load("astronaut")
    faces = det.detect(astronaut)
    modes = row([render(astronaut, faces, m) for m in ("box", "blur", "pixelate")])
    cv2.imwrite(str(OUT / "modes.jpg"), modes, [cv2.IMWRITE_JPEG_QUALITY, 88])

    tiles = []
    for name in ("astronaut", "camera", "chelsea", "coffee"):
        img = load(name)
        found = det.detect(img)
        tile = cv2.resize(render(img, found, "box"), None, fx=320 / img.shape[0], fy=320 / img.shape[0])
        tiles.append(caption(tile, f"{name}: {len(found)} face(s)"))
    cv2.imwrite(str(OUT / "examples.jpg"), row(tiles, height=356), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("wrote", ", ".join(p.name for p in sorted(OUT.glob("*.jpg"))))


if __name__ == "__main__":
    main()
