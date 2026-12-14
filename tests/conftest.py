import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from skimage import data

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


def _bgr(name: str) -> np.ndarray:
    img = getattr(data, name)()
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


@pytest.fixture(scope="session")
def astronaut() -> np.ndarray:  # one face, public domain (NASA)
    return _bgr("astronaut")


@pytest.fixture(scope="session")
def coffee() -> np.ndarray:  # no face, CC0
    return _bgr("coffee")


@pytest.fixture(scope="session")
def cat() -> np.ndarray:  # a cat's face, which should not count, CC0
    return _bgr("chelsea")


@pytest.fixture(scope="session")
def detector():
    from facedet import FaceDetector

    return FaceDetector(backend="onnx")
