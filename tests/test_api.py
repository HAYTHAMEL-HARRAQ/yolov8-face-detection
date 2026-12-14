import cv2
import pytest
from fastapi.testclient import TestClient

from facedet import api


@pytest.fixture(scope="module")
def client():
    with TestClient(api.app) as c:
        yield c


def _jpeg(img) -> bytes:
    return cv2.imencode(".jpg", img)[1].tobytes()


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["backend"] == "onnx"


def test_index_page(client):
    r = client.get("/")
    assert r.status_code == 200 and "Face detection" in r.text


def test_detect_json(client, astronaut):
    r = client.post("/api/detect", files={"image": ("a.jpg", _jpeg(astronaut), "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 1 and body["image"] == {"width": 512, "height": 512}
    assert set(body["faces"][0]) == {"x1", "y1", "x2", "y2", "confidence"}
    assert body["inference_ms"] > 0


def test_detect_conf_param(client, astronaut):
    r = client.post("/api/detect?conf=0.99", files={"image": ("a.jpg", _jpeg(astronaut), "image/jpeg")})
    assert r.json()["count"] == 0
    r = client.post("/api/detect?conf=5", files={"image": ("a.jpg", _jpeg(astronaut), "image/jpeg")})
    assert r.status_code == 422


@pytest.mark.parametrize("mode", ["box", "blur", "pixelate"])
def test_annotate_returns_jpeg(client, astronaut, mode):
    r = client.post(f"/api/annotate?mode={mode}", files={"image": ("a.jpg", _jpeg(astronaut), "image/jpeg")})
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert r.headers["x-face-count"] == "1"
    assert r.content[:2] == b"\xff\xd8"


def test_annotate_bad_mode(client, astronaut):
    r = client.post("/api/annotate?mode=sketch", files={"image": ("a.jpg", _jpeg(astronaut), "image/jpeg")})
    assert r.status_code == 422


def test_not_an_image(client):
    r = client.post("/api/detect", files={"image": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 400


def test_empty_upload(client):
    r = client.post("/api/detect", files={"image": ("x.jpg", b"", "image/jpeg")})
    assert r.status_code == 400


def test_too_large(client, astronaut, monkeypatch):
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 1000)
    r = client.post("/api/detect", files={"image": ("a.jpg", _jpeg(astronaut), "image/jpeg")})
    assert r.status_code == 413


def test_huge_image_is_downscaled_and_boxes_mapped_back(client, astronaut, monkeypatch):
    monkeypatch.setattr(api, "MAX_SIDE", 256)
    r = client.post("/api/detect", files={"image": ("a.jpg", _jpeg(astronaut), "image/jpeg")})
    face = r.json()["faces"][0]
    assert 150 < face["x1"] < 195 and 250 < face["x2"] < 300  # original-image coordinates
