import numpy as np
import pytest

from facedet import Face, FaceDetector
from facedet.detector import resolve_model
from facedet.visualize import anonymize, draw_boxes, render


def test_finds_the_astronaut(detector, astronaut):
    faces = detector.detect(astronaut)
    assert len(faces) == 1
    face = faces[0]
    assert face.confidence > 0.6
    # the face sits roughly at x 170-280, y 65-185 in the 512x512 image
    assert 150 < face.x1 < 195 and 250 < face.x2 < 300
    assert 45 < face.y1 < 90 and 160 < face.y2 < 205


def test_no_faces_on_coffee_or_cat(detector, coffee, cat):
    assert detector.detect(coffee) == []
    assert detector.detect(cat) == []


def test_threshold_override(detector, astronaut):
    assert detector.detect(astronaut, conf=0.99) == []


def test_grayscale_and_odd_sizes(detector, astronaut):
    gray = np.repeat(astronaut.mean(axis=2, keepdims=True), 3, axis=2).astype(np.uint8)
    assert len(detector.detect(gray)) == 1
    small = astronaut[::3, ::2]  # 171x256, not a multiple of 32
    assert len(detector.detect(np.ascontiguousarray(small))) == 1


@pytest.mark.parametrize("bad", [np.zeros((10, 10), np.uint8), np.zeros((10, 10, 4), np.uint8), None])
def test_rejects_non_bgr(detector, bad):
    with pytest.raises(ValueError):
        detector.detect(bad)


def test_bad_backend_and_missing_model(tmp_path):
    with pytest.raises(ValueError):
        FaceDetector(backend="tflite")
    with pytest.raises(FileNotFoundError):
        resolve_model(tmp_path / "nope.onnx", "auto")


def test_backend_must_match_file():
    with pytest.raises(ValueError):
        resolve_model("models/face_yolov8n.onnx", "torch")


def test_face_dict():
    d = Face(1.234, 2.0, 11.0, 22.0, 0.876543).to_dict()
    assert d == {"x1": 1.2, "y1": 2.0, "x2": 11.0, "y2": 22.0, "confidence": 0.8765}


def test_rendering_changes_only_the_face(astronaut):
    face = Face(172, 67, 280, 182, 0.9)
    for mode in ("blur", "pixelate"):
        out = anonymize(astronaut, [face], mode)
        assert not np.array_equal(out[67:182, 172:280], astronaut[67:182, 172:280])
        np.testing.assert_array_equal(out[300:, :], astronaut[300:, :])
    boxed = draw_boxes(astronaut, [face])
    assert boxed.shape == astronaut.shape and not np.array_equal(boxed, astronaut)
    with pytest.raises(ValueError):
        render(astronaut, [face], "sketch")


def test_rendering_ignores_boxes_outside_the_image(astronaut):
    out = render(astronaut, [Face(-50, -50, 1, 1, 0.5), Face(600, 600, 700, 700, 0.5)], "blur")
    assert out.shape == astronaut.shape
