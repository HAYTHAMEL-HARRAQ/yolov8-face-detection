"""The ONNX pipeline must match the original Ultralytics checkpoint."""

import numpy as np
import pytest

pytest.importorskip("ultralytics")

from facedet import FaceDetector  # noqa: E402


@pytest.mark.parametrize("crop", [None, (slice(0, 400), slice(0, 512)), (slice(0, 512), slice(100, 400))])
def test_onnx_matches_torch(astronaut, crop):
    image = astronaut if crop is None else np.ascontiguousarray(astronaut[crop])
    a = FaceDetector(backend="onnx").detect(image)
    b = FaceDetector(backend="torch").detect(image)
    assert len(a) == len(b) == 1
    np.testing.assert_allclose([a[0].x1, a[0].y1, a[0].x2, a[0].y2], [b[0].x1, b[0].y1, b[0].x2, b[0].y2], atol=1.0)
    assert a[0].confidence == pytest.approx(b[0].confidence, abs=0.01)
